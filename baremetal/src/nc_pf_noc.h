// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Low-level NoC 0/1 (FIFO-race-free counter-polled), 120-core barrier, ERISC1 collectives,
// 3-TRISC + BRISC 2D-mcast 64x64 dense GEMM engine, and local 16-row single-copy MoE/LM-head MVMUL
// for NemoChonk-Nano overlay_prefill (Hard Laws #1, #3, #5 compliant).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "mm_bench.h"
#include "nc_fw_common.h"
#include "nc_pf_trisc.h"
#include "qb2_eth.h"

namespace nc_pf {

constexpr uint32_t kNoc0 = 0xFFB20000u;
constexpr uint32_t kNoc1 = 0xFFB30000u;
constexpr uint32_t kNocOutIdBase = 0x240u;
constexpr uint32_t kNoc0AtResp = kNoc0 + 0x200u;
constexpr uint32_t kNoc0WrAck = kNoc0 + 0x204u;
constexpr uint32_t kNoc0RdResp = kNoc0 + 0x208u;
constexpr uint32_t kNoc0PostedSent = kNoc0 + 0x22Cu;
constexpr uint32_t kNoc1WrAck = kNoc1 + 0x204u;
constexpr uint32_t kSoftReset = 0xFFB121B0u;
constexpr uint32_t kTrisc0Pc = 0xFFB12228u;
constexpr uint32_t kTrisc1Pc = 0xFFB1222Cu;
constexpr uint32_t kTrisc2Pc = 0xFFB12230u;
constexpr uint32_t kTriscPcOvr = 0xFFB12234u;
constexpr uint32_t kNcriscPc = 0xFFB12238u;
constexpr uint32_t kNcriscPcOvr = 0xFFB1223Cu;
constexpr uint32_t kSubResetBits = (1u << 12) | (1u << 13) | (1u << 14) | (1u << 18);

// Per-layer prefill-only flags stored in unused NcLayerDesc::pad (ZERO decode ABI change!)
constexpr uint32_t kPfFlagSpLatent = 1u << 0; // full pf_moe_gate/down/up on every chip (SP-local C/4)
constexpr uint32_t kPfFlagSpFfn = 1u << 1;    // full pf_ffn_w1/w2 (shared/dense) on every chip (SP-local C/4)

// Shared step_faces policy (MUST match upload_pf_64x64_* in src/nc_runtime.cpp; 0 B extra GDDR6!):
//   k_blocks == 6  (K=384 gdp.wo):           sf=24 (k_steps=1, ZERO partial reloads!)
//   k_blocks == 12 (K=768 SP moe_up):        sf=24 (k_steps=2, 1 partial reload, 1 macro!)
//   k_blocks % 4 == 0 (K=3072,1536,1024,256): sf=16 (4x fewer FP32 partial reloads!)
//   k_blocks == 3     (K=192 moe_up):         sf=12 (k_steps=1, ZERO partial reloads!)
//   k_blocks % 2 == 0 (K=128):                sf=8  (2x fewer partial reloads!)
//   else:                                     sf=4
static inline constexpr uint32_t pf_gemm64_step_faces(uint32_t k_blocks) {
    if (k_blocks == 6u || k_blocks == 12u) {
        return 24u;
    }
    if ((k_blocks & 3u) == 0u) {
        return 16u;
    }
    if (k_blocks == 3u) {
        return 12u;
    }
    if ((k_blocks & 1u) == 0u) {
        return 8u;
    }
    return 4u;
}

// 8-channel striped prefill DRAM scratch offsets (relative to cfg.pf_scratch_dram_addr, NC_PF_SCRATCH_CH_BYTES/ch)
// All sizes are computed strictly from NC_PF_MAX_CHUNK (native C=4096) and compile-time checked!
constexpr uint32_t kPfMaxSlots = (NC_PF_MAX_CHUNK + 7u) >> 3;        // 512 slots/ch at C=4096
constexpr uint32_t kPfMaxMBlks = (NC_PF_MAX_CHUNK + 63u) >> 6;       // 64 m_blocks at C=4096
constexpr uint32_t kPfMaxTChunks = (NC_PF_MAX_CHUNK + 15u) >> 4;     // 256 16-tok chunks at C=4096

constexpr uint32_t kPfScrStreams = 0x000000u; // 9.0 MiB/ch: R_streams[3][C][3072] BF16 (ch = t&7, slot = t>>3)
constexpr uint32_t kPfScrStreamsBytes = kPfMaxSlots * 3u * NC_DIM * 2u;

constexpr uint32_t kPfScrABlk = kPfScrStreams + kPfScrStreamsBytes; // 3.0 MiB/ch: 64x64 blocked BF16 A (ch = mb&7)
constexpr uint32_t kPfScrABlkBytes = ((kPfMaxMBlks + 7u) >> 3) * 48u * TT_MM_BF16_BLOCK_BYTES;

constexpr uint32_t kPfScrOBlk = kPfScrABlk + kPfScrABlkBytes; // 4.5 MiB/ch: 64x64 blocked BF16 Out (max N=4608=72*64)
constexpr uint32_t kPfScrOBlkBytes = ((kPfMaxMBlks * 72u + 7u) >> 3) * TT_MM_BF16_BLOCK_BYTES;

constexpr uint32_t kPfScrRmA = kPfScrOBlk + kPfScrOBlkBytes; // 3.0 MiB/ch: row-major BF16 [C, <=3072] (ch = t&7)
constexpr uint32_t kPfScrRmABytes = kPfMaxSlots * NC_DIM * 2u;

constexpr uint32_t kPfScrRmB = kPfScrRmA + kPfScrRmABytes; // 4.5 MiB/ch: row-major BF16 [C, <=4608] (ch = t&7)
constexpr uint32_t kPfScrRmBBytes = kPfMaxSlots * 4608u * 2u;

constexpr uint32_t kPfScrRmC = kPfScrRmB + kPfScrRmBBytes; // 3.0 MiB/ch: row-major BF16 [C, <=3072] (ch = t&7)
constexpr uint32_t kPfScrRmCBytes = kPfMaxSlots * NC_DIM * 2u;

// 15.0 MiB/ch: shared across strictly disjoint phases:
//   (a) MoE ExpOut FP32[C][10][768] (15.0 MiB/ch)
//   (b) ERISC DRAM8 All-Gather staging (<= 4 x 3.0 MiB = 12.0 MiB/ch)
//   (c) GDP Steps 2..5 intermediates (db_dram + conv_out + qknorm_out + ssm_o = 11.125 MiB/ch, dead before Step 6 AR!)
constexpr uint32_t kPfScrExpOut = kPfScrRmC + kPfScrRmCBytes;
constexpr uint32_t kPfScrExpOutBytes = kPfMaxSlots * NC_TOP_K * 768u * 4u;

// 1.5 MiB/ch: dedicated MoE Pre->Post persistent region (z_lat + raw routes + inverted buckets; NEVER clobbered!)
constexpr uint32_t kPfScrMoePersist = kPfScrExpOut + kPfScrExpOutBytes;
constexpr uint32_t kPfScrMoePersistBytes = 0x180000u;

// 8.5 MiB/ch: DSA / MoE pre / MoE post / future WY-GDP scratch intermediates
constexpr uint32_t kPfScrMisc = kPfScrMoePersist + kPfScrMoePersistBytes;
constexpr uint32_t kPfScrMiscBytes = NC_PF_SCRATCH_CH_BYTES - kPfScrMisc;

static_assert(kPfScrExpOutBytes >= 4u * kPfMaxSlots * NC_DIM * 2u, "kPfScrExpOut must hold 4x ERISC AG staging");
static_assert(kPfScrMisc < NC_PF_SCRATCH_CH_BYTES, "pf_scratch layout overflow");
static_assert(kPfScrMiscBytes >= 0x800000u, "kPfScrMisc must provide >= 8 MiB/ch");

static uint32_t g_sync_epoch = 0u;
static uint32_t g_mm_seq = 0u;
static uint32_t g_mvmul_seq = 0u;
static uint32_t g_vec_op_seq = 0u;
static uint64_t g_eth_cycles = 0u;
static uint32_t g_trisc_mode = 0u; // 0=none, 1=MM64, 2=MVMUL16, 3=DSA/VEC

static inline volatile NcVecOpDesc &pf_vec_desc() {
    return *(volatile NcVecOpDesc *)NC_VEC_OP_ADDR;
}
static inline void pf_run_vec_op(uint32_t trisc_cmd);

static inline const volatile NcDecCfg &cfg_ro() {
    return *(const volatile NcDecCfg *)NC_DEC_CFG_ADDR;
}

static inline volatile NcDecCmd &cmd_rw() {
    return *(volatile NcDecCmd *)NC_DEC_CMD_ADDR;
}

static inline const volatile NcLayerDesc &layer_desc(uint32_t bi) {
    return ((const volatile NcLayerDesc *)NC_DEC_LAYERS_ADDR)[bi];
}

static inline volatile NcDecMailbox &mvmul_mb() {
    return *(volatile NcDecMailbox *)NC_DEC_MB_ADDR;
}

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline void disable_dcache_and_sg() {
    __asm__ volatile("csrrsi x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw\n\t"
                     "li t1, 0x40008\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw"
                     :
                     :
                     : "t1", "memory");
}

static inline void ten_cfg(uint32_t reg, uint32_t val) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, val);
}

static inline bool noc_id_idle(uint32_t base, uint32_t id) {
    return (PHYS_RD32(base + kNocOutIdBase + id * 4u) & 0xFFu) == 0u;
}

static inline void noc_wait_id(uint32_t base, uint32_t id) {
    while (!noc_id_idle(base, id)) {
    }
}

static inline void noc_wait_cmd_all(uint32_t noc) {
    while (PHYS_RD32(noc + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
           PHYS_RD32(noc + 3u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
    }
}

static inline void noc0_read_raw(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                 uint32_t vc) {
    const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
}

// FIFO-race-free synchronous NOC0 read using exact hardware RD_RESP counter!
static inline void noc0_read_sync(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        const uint32_t expected = PHYS_RD32(kNoc0RdResp) + 1u;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, ch, 8u, 0u);
        while (PHYS_RD32(kNoc0RdResp) != expected) {
        }
        off += ch;
    }
    FENCE();
}

static inline void noc0_read_chunked(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                     uint32_t id, uint32_t vc, uint32_t &rd_issued) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6u) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, ch, id, vc);
        ++rd_issued;
        off += ch;
    }
}

// Lock-free NOC0 atomic fetch-add (+1) returning the pre-increment uint32_t value!
// Hard Law: BOTH targ_l1 (on targ_coord) AND ret_l1 (on caller) MUST be 16B-aligned in shared L1 (NEVER stack!).
static inline uint32_t noc0_atomic_inc_get(uint32_t targ_coord, uint32_t targ_l1, uint32_t ret_l1) {
    const uint32_t base = kNoc0 + 2u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    const uint32_t expected = PHYS_RD32(kNoc0AtResp) + 1u;
    PHYS_WR32(base + NOC_TARG_ADDR_LO, targ_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, targ_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, ret_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, self_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, 0u);
    PHYS_WR32(base + NOC_CTRL, 0x01u | 0x10u | 0x80u | (1u << 13)); // non-posted atomic inc-get, static VC 1
    PHYS_WR32(base + NOC_AT_LEN_BE, (1u << 12) | (31u << 2) | ((targ_l1 >> 2) & 0x3u));
    PHYS_WR32(base + NOC_AT_DATA, 1u);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    while (PHYS_RD32(kNoc0AtResp) != expected) {
    }
    FENCE();
    return *(volatile uint32_t *)ret_l1;
}

static inline void noc0_write_sync(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc0WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while (PHYS_RD32(kNoc0WrAck) != expected) {
        }
        off += ch;
    }
}

static inline void noc1_write_sync(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                   uint32_t vc = 0u) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc1WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while (PHYS_RD32(kNoc1WrAck) != expected) {
        }
        off += ch;
    }
}

static inline void noc_write_async(uint32_t noc, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                   uint32_t id, bool nonposted, uint32_t vc) {
    const uint32_t base = noc + 1u * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd_all(noc);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, PHYS_RD32(noc + NOC_ID_LOGICAL) & 0xFFFu);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | (nonposted ? 0x10u : 0u) | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    if (nonposted) {
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
    }
}

static inline void noc0_mcast_all(uint32_t dst_l1, uint32_t src_l1, uint32_t bytes, bool copy_self = true) {
    const volatile NcDecCfg &c = cfg_ro();
    if (copy_self && dst_l1 != src_l1) {
        auto *d = (uint32_t *)dst_l1;
        const auto *s = (const uint32_t *)src_l1;
        for (uint32_t i = 0u; i < (bytes >> 2); ++i) {
            d[i] = s[i];
        }
        FENCE();
    }
    if (c.num_cores <= 1u) {
        return;
    }
    const uint32_t base = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    constexpr uint32_t kMaxChunk = 16384u;
    const uint32_t cast_reserve = c.is_silicon ? 0u : 0x100u;
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | cast_reserve;
    uint32_t posted = PHYS_RD32(kNoc0PostedSent);
    const uint32_t nr = c.num_rects;
    for (uint32_t r = 0u; r < nr; ++r) {
        const uint32_t x0 = c.rects[r][0];
        const uint32_t y0 = c.rects[r][1];
        const uint32_t x1 = c.rects[r][2];
        const uint32_t y1 = c.rects[r][3];
        const uint32_t mcast_coord = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
        uint32_t off = 0u;
        while (off < bytes) {
            const uint32_t rem = bytes - off;
            const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
            while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
            }
            PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
            PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
            PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
            PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1 + off);
            PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
            PHYS_WR32(base + NOC_RET_ADDR_HI, mcast_coord);
            PHYS_WR32(base + NOC_PACKET_TAG, 0u);
            PHYS_WR32(base + NOC_CTRL, kMcastCtrl);
            PHYS_WR32(base + NOC_AT_LEN_BE, ch);
            PHYS_WR32(base + NOC_CMD_CTRL, 1u);
            ++posted;
            off += ch;
        }
    }
    while (PHYS_RD32(kNoc0PostedSent) != posted) {
    }
    FENCE();
}

static inline void noc_drain_all() {
    for (uint32_t id = 0u; id < 16u; ++id) {
        noc_wait_id(kNoc0, id);
        noc_wait_id(kNoc1, id);
    }
    FENCE();
}

// Race-free 120-core barrier (Hard Law #1: drains pending txns first!)
[[gnu::noinline]] static void sync_chip() {
    noc_drain_all();
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t epoch = ++g_sync_epoch;
    if (nc <= 1u) {
        return;
    }
    volatile uint32_t *go_ptr = (volatile uint32_t *)NC_DEC_SYNC_GO_ADDR;
    if (rank == 0u) {
        for (uint32_t r = 1u; r < nc; ++r) {
            volatile uint32_t *arr = (volatile uint32_t *)(NC_DEC_SYNC_ARR_ADDR + r * 16u);
            while (*arr != epoch) {
                FENCE();
            }
        }
        *go_ptr = epoch;
        FENCE();
        noc0_mcast_all(NC_DEC_SYNC_GO_ADDR, NC_DEC_SYNC_GO_ADDR, 16u);
    } else {
        volatile uint32_t *my_slot = (volatile uint32_t *)(NC_DEC_SYNC_ARR_ADDR + rank * 16u);
        *my_slot = epoch;
        FENCE();
        noc0_write_sync(c.lead_coord, NC_DEC_SYNC_ARR_ADDR + rank * 16u, NC_DEC_SYNC_ARR_ADDR + rank * 16u, 16u);
        while (*go_ptr != epoch) {
            FENCE();
        }
    }
    FENCE();
}

// ============================================================================
// Resident ERISC1 4-Chip Collectives (identical protocol to overlay_decode!)
// ============================================================================
[[maybe_unused, gnu::noinline]] static void erisc_all_gather_lead(uint32_t dst_base_l1, uint32_t dst_stride,
                                                                  uint32_t total_bytes) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    const uint32_t t0 = wall_clock();
    volatile TtQb2EthTrigger *trig = (volatile TtQb2EthTrigger *)NC_DEC_ETH_TRIG_ADDR;
    const uint32_t seq = trig->seq + 1u;
    const uint32_t q_bytes = total_bytes >> 2;
    const uint32_t src_addr = dst_base_l1 + c.chip_rank * dst_stride;

    trig->seq = seq;
    trig->q_bytes = q_bytes;
    trig->src_coord = c.lead_noc1_coord;
    trig->src_addr = src_addr;
    trig->dst_coord = c.lead_noc1_coord;
    trig->dst_base = dst_base_l1;
    trig->dst_stride = dst_stride;
    trig->flags = 0u;
    FENCE();

    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        noc1_write_sync(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 4u, NC_DEC_ETH_TRIG_ADDR + 4u, 28u, 0u);
    }
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        noc1_write_sync(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 0u, NC_DEC_ETH_TRIG_ADDR + 0u, 4u, 0u);
    }
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        volatile uint32_t *done_p = (volatile uint32_t *)(NC_DEC_ETH_DONE_ADDR + lane * 16u);
        while (*done_p != seq) {
            FENCE();
        }
    }
    FENCE();
    g_eth_cycles += (wall_clock() - t0);
}

// 8-channel striped DRAM hardware ERISC1 All-Gather (TT_ETH_FLAG_STRIPED8):
// Gathers [src_dram, src_dram + ch_bytes) across all 8 DRAM channels from all 4 chips
// into dst_base_dram + chip_c * ch_bytes (for c != chip_rank; local chip stays in src_dram!).
[[gnu::noinline]] static void erisc_dram8_all_gather(uint32_t src_dram, uint32_t dst_base_dram, uint32_t ch_bytes) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    sync_chip(); // Hard Law #1: drain all Tensix DRAM traffic before ERISC1 touches DRAM on NoC 1!
    if (c.core_rank == 0u) {
        const uint32_t t0 = wall_clock();
        volatile TtQb2EthTrigger *trig = (volatile TtQb2EthTrigger *)NC_DEC_ETH_TRIG_ADDR;
        const uint32_t seq = trig->seq + 1u;

        trig->seq = seq;
        trig->q_bytes = ch_bytes << 1; // erisc_qb2.cpp: ch_bytes = q_bytes >> 1
        trig->src_coord = 0u;
        trig->src_addr = src_dram;
        trig->dst_coord = 0u;
        trig->dst_base = dst_base_dram;
        trig->dst_stride = ch_bytes;
        trig->flags = TT_ETH_FLAG_STRIPED8 | 1u;
        FENCE();

        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            noc1_write_sync(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 4u, NC_DEC_ETH_TRIG_ADDR + 4u, 28u, 0u);
        }
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            noc1_write_sync(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 0u, NC_DEC_ETH_TRIG_ADDR + 0u, 4u, 0u);
        }
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            volatile uint32_t *done_p = (volatile uint32_t *)(NC_DEC_ETH_DONE_ADDR + lane * 16u);
            while (*done_p != seq) {
                FENCE();
            }
        }
        FENCE();
        g_eth_cycles += (wall_clock() - t0);
    }
    sync_chip();
}

// 8-channel striped DRAM hardware ERISC1 Reduce-Scatter (TT_ETH_FLAG_RS_STRIPED8):
// Every chip holds 4 contiguous shards per channel at src_dram + s * ch_shard (s = 0..3).
// Chip r receives remote peer p's shard r at dst_base_dram + p * ch_shard (for p != r);
// local chip r's own shard r remains at src_dram + r * ch_shard!
[[gnu::noinline, maybe_unused]] static void erisc_dram8_reduce_scatter(uint32_t src_dram, uint32_t dst_base_dram,
                                                                       uint32_t ch_shard) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    sync_chip(); // Hard Law #1: drain all Tensix DRAM traffic before ERISC1 touches DRAM on NoC 1!
    if (c.core_rank == 0u) {
        const uint32_t t0 = wall_clock();
        volatile TtQb2EthTrigger *trig = (volatile TtQb2EthTrigger *)NC_DEC_ETH_TRIG_ADDR;
        const uint32_t seq = trig->seq + 1u;

        trig->seq = seq;
        trig->q_bytes = ch_shard; // erisc_qb2.cpp: rs_striped8 uses ch_bytes = q_bytes directly!
        trig->src_coord = 0u;
        trig->src_addr = src_dram;
        trig->dst_coord = 0u;
        trig->dst_base = dst_base_dram;
        trig->dst_stride = ch_shard;
        trig->flags = TT_ETH_FLAG_RS_STRIPED8 | 1u;
        FENCE();

        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            noc1_write_sync(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 4u, NC_DEC_ETH_TRIG_ADDR + 4u, 28u, 0u);
        }
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            noc1_write_sync(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 0u, NC_DEC_ETH_TRIG_ADDR + 0u, 4u, 0u);
        }
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            volatile uint32_t *done_p = (volatile uint32_t *)(NC_DEC_ETH_DONE_ADDR + lane * 16u);
            while (*done_p != seq) {
                FENCE();
            }
        }
        FENCE();
        g_eth_cycles += (wall_clock() - t0);
    }
    sync_chip();
}

// 120-core parallel token-striped DRAM BF16 AllReduce via hardware TT_ETH_FLAG_STRIPED8 + SFPU_AR_SUM!
// Staging uses kPfScrExpOut (1,920 KiB/ch free below kPfMoeZLatOff; max 4 x 384 KiB = 1,536 KiB/ch).
[[gnu::noinline]] static void pf_all_reduce_bf16_rm(uint32_t rm_dram, uint32_t C, uint32_t dim, uint32_t row_stride_b) {
    const uint32_t t_prof = wall_clock();
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t max_slots = (C + 7u) >> 3;
    const uint32_t ch_bytes = (max_slots * row_stride_b + 63u) & ~63u;
    const uint32_t stage_dram = c.pf_scratch_dram_addr + kPfScrExpOut;

    erisc_dram8_all_gather(rm_dram, stage_dram, ch_bytes);

    const uint32_t row_b = dim * 2u;
    const uint32_t slot_stride_l1 = (row_b + 255u) & ~255u;
    const uint32_t in_base = NC_PF_SCRATCH_ADDR;
    const uint32_t out_base = in_base + 4u * slot_stride_l1;
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t out_ping = 0u;

    for (uint32_t t = rank; t < C; t += nc) {
        const uint32_t ch = t & 7u;
        const uint32_t off = (t >> 3) * row_stride_b;
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        for (uint32_t chp = 0u; chp < 4u; ++chp) {
            const uint32_t src_addr = (chp == c.chip_rank) ? (rm_dram + off) : (stage_dram + chp * ch_bytes + off);
            noc0_read_chunked(c.dram_noc0[ch], src_addr, in_base + chp * slot_stride_l1, row_b, chp, vc, rd_t);
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
        }
        // Drain previous write to this ping-pong output buffer before overwriting it
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 2u) {
        }
        const uint32_t out_l1 = out_base + out_ping * slot_stride_l1;
        if ((dim & 63u) == 0u) {
            volatile NcVecOpDesc &vd = pf_vec_desc();
            vd.mode = 0u;
            vd.n_rows = dim >> 4;
            vd.src0_l1 = in_base + 0u * slot_stride_l1;
            vd.src1_l1 = in_base + 1u * slot_stride_l1;
            vd.src2_l1 = in_base + 2u * slot_stride_l1;
            vd.src3_l1 = in_base + 3u * slot_stride_l1;
            vd.out0_l1 = out_l1;
            pf_run_vec_op(NC_PF_TRISC_SFPU_AR_SUM);
        } else {
            const auto *p0 = (const uint16_t *)(in_base + 0u * slot_stride_l1);
            const auto *p1 = (const uint16_t *)(in_base + 1u * slot_stride_l1);
            const auto *p2 = (const uint16_t *)(in_base + 2u * slot_stride_l1);
            const auto *p3 = (const uint16_t *)(in_base + 3u * slot_stride_l1);
            auto *out = (uint16_t *)out_l1;
            for (uint32_t i = 0u; i < dim; ++i) {
                const float s = nc_math::bf16_to_f32(p0[i]) + nc_math::bf16_to_f32(p1[i]) +
                                nc_math::bf16_to_f32(p2[i]) + nc_math::bf16_to_f32(p3[i]);
                out[i] = nc_math::f32_to_bf16(s);
            }
            FENCE();
        }
        const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
        const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, out_l1);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, rm_dram + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, c.dram_noc1[ch]);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (vc << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, row_b);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        ++wr_issued;
        out_ping ^= 1u;
    }
    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
    }
    sync_chip();
    nc_prof_add(rank, 15u, wall_clock() - t_prof);
}

// 120-core parallel token-striped DRAM FP32 AllReduce via hardware TT_ETH_FLAG_STRIPED8 + SFPU_AR_SUM!
[[gnu::noinline, maybe_unused]] static void pf_all_reduce_f32_rm(uint32_t rm_dram, uint32_t C, uint32_t dim,
                                                                 uint32_t row_stride_b) {
    const uint32_t t_prof = wall_clock();
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t max_slots = (C + 7u) >> 3;
    const uint32_t ch_bytes = (max_slots * row_stride_b + 63u) & ~63u;
    const uint32_t stage_dram = c.pf_scratch_dram_addr + kPfScrExpOut;

    erisc_dram8_all_gather(rm_dram, stage_dram, ch_bytes);

    const uint32_t row_b = dim * 4u;
    const uint32_t slot_stride_l1 = (row_b + 255u) & ~255u;
    const uint32_t in_base = NC_PF_SCRATCH_ADDR;
    const uint32_t out_base = in_base + 4u * slot_stride_l1;
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t out_ping = 0u;

    for (uint32_t t = rank; t < C; t += nc) {
        const uint32_t ch = t & 7u;
        const uint32_t off = (t >> 3) * row_stride_b;
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        for (uint32_t chp = 0u; chp < 4u; ++chp) {
            const uint32_t src_addr = (chp == c.chip_rank) ? (rm_dram + off) : (stage_dram + chp * ch_bytes + off);
            noc0_read_chunked(c.dram_noc0[ch], src_addr, in_base + chp * slot_stride_l1, row_b, chp, vc, rd_t);
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
        }
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 2u) {
        }
        const uint32_t out_l1 = out_base + out_ping * slot_stride_l1;
        if ((dim & 63u) == 0u) {
            volatile NcVecOpDesc &vd = pf_vec_desc();
            vd.mode = 1u;
            vd.n_rows = dim >> 4;
            vd.src0_l1 = in_base + 0u * slot_stride_l1;
            vd.src1_l1 = in_base + 1u * slot_stride_l1;
            vd.src2_l1 = in_base + 2u * slot_stride_l1;
            vd.src3_l1 = in_base + 3u * slot_stride_l1;
            vd.out0_l1 = out_l1;
            pf_run_vec_op(NC_PF_TRISC_SFPU_AR_SUM);
        } else {
            const auto *p0 = (const float *)(in_base + 0u * slot_stride_l1);
            const auto *p1 = (const float *)(in_base + 1u * slot_stride_l1);
            const auto *p2 = (const float *)(in_base + 2u * slot_stride_l1);
            const auto *p3 = (const float *)(in_base + 3u * slot_stride_l1);
            auto *out = (float *)out_l1;
            for (uint32_t i = 0u; i < dim; ++i) {
                out[i] = p0[i] + p1[i] + p2[i] + p3[i];
            }
            FENCE();
        }
        const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
        const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, out_l1);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, rm_dram + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, c.dram_noc1[ch]);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (vc << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, row_b);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        ++wr_issued;
        out_ping ^= 1u;
    }
    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
    }
    sync_chip();
    nc_prof_add(rank, 15u, wall_clock() - t_prof);
}

// 120-core parallel token-striped DRAM BF16 AllGather via hardware TT_ETH_FLAG_STRIPED8 (ZERO BRISC copy!)
[[gnu::noinline]] static void pf_all_gather_bf16_rm(uint32_t src_rm, uint32_t dst_rm, uint32_t C, uint32_t slice_dim,
                                                    uint32_t src_stride_b, uint32_t dst_stride_b) {
    const uint32_t t_prof = wall_clock();
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t s_b = slice_dim * 2u;
    const uint32_t d_b = slice_dim * 8u;
    const uint32_t max_slots = (C + 7u) >> 3;
    const uint32_t ch_bytes = (max_slots * src_stride_b + 63u) & ~63u;
    const uint32_t stage_dram = c.pf_scratch_dram_addr + kPfScrExpOut;

    if (c.num_chips > 1u) {
        erisc_dram8_all_gather(src_rm, stage_dram, ch_bytes);
    }

    const uint32_t row_slot_l1 = (d_b + 255u) & ~255u;
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t ping = 0u;
    for (uint32_t t = rank; t < C; t += nc) {
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 2u) {
        }
        const uint32_t ch = t & 7u;
        const uint32_t slot = t >> 3;
        const uint32_t buf_l1 = NC_PF_SCRATCH_ADDR + ping * row_slot_l1;
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        const uint32_t nchips = c.num_chips;
        for (uint32_t chp = 0u; chp < nchips; ++chp) {
            const uint32_t saddr =
                (chp == c.chip_rank) ? (src_rm + slot * src_stride_b) : (stage_dram + chp * ch_bytes + slot * src_stride_b);
            noc0_read_chunked(c.dram_noc0[ch], saddr, buf_l1 + chp * s_b, s_b, chp, vc, rd_t);
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
        }
        const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
        const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, buf_l1);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_rm + slot * dst_stride_b);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, c.dram_noc1[ch]);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (vc << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, (nchips > 1u) ? d_b : s_b);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        ++wr_issued;
        ping ^= 1u;
    }
    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
    }
    sync_chip();
    nc_prof_add(rank, 15u, wall_clock() - t_prof);
}

// 120-core parallel token-striped DRAM FP32 AllGather via hardware TT_ETH_FLAG_STRIPED8 (ZERO BRISC copy!)
[[gnu::noinline, maybe_unused]] static void pf_all_gather_f32_rm(uint32_t src_rm, uint32_t dst_rm, uint32_t C,
                                                                 uint32_t slice_dim, uint32_t src_stride_b,
                                                                 uint32_t dst_stride_b) {
    const uint32_t t_prof = wall_clock();
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t s_b = slice_dim * 4u;
    const uint32_t d_b = slice_dim * 16u;
    const uint32_t max_slots = (C + 7u) >> 3;
    const uint32_t ch_bytes = (max_slots * src_stride_b + 63u) & ~63u;
    const uint32_t stage_dram = c.pf_scratch_dram_addr + kPfScrExpOut;

    if (c.num_chips > 1u) {
        erisc_dram8_all_gather(src_rm, stage_dram, ch_bytes);
    }

    const uint32_t row_slot_l1 = (d_b + 255u) & ~255u;
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t ping = 0u;
    for (uint32_t t = rank; t < C; t += nc) {
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 2u) {
        }
        const uint32_t ch = t & 7u;
        const uint32_t slot = t >> 3;
        const uint32_t buf_l1 = NC_PF_SCRATCH_ADDR + ping * row_slot_l1;
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        const uint32_t nchips = c.num_chips;
        for (uint32_t chp = 0u; chp < nchips; ++chp) {
            const uint32_t saddr =
                (chp == c.chip_rank) ? (src_rm + slot * src_stride_b) : (stage_dram + chp * ch_bytes + slot * src_stride_b);
            noc0_read_chunked(c.dram_noc0[ch], saddr, buf_l1 + chp * s_b, s_b, chp, vc, rd_t);
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) ||
               !noc_id_idle(kNoc0, 2u) || !noc_id_idle(kNoc0, 3u)) {
        }
        const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
        const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, buf_l1);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_rm + slot * dst_stride_b);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, c.dram_noc1[ch]);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (vc << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, (nchips > 1u) ? d_b : s_b);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        ++wr_issued;
        ping ^= 1u;
    }
    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
    }
    sync_chip();
    nc_prof_add(rank, 15u, wall_clock() - t_prof);
}

// ============================================================================
// Dual-Mode TRISC Boot, Mode Switching, and Park
// ============================================================================
static inline uint32_t trisc_issue(uint32_t idx, uint32_t cmd, uint32_t a0 = 0u, uint32_t a1 = 0u, uint32_t a2 = 0u,
                                   uint32_t a3 = 0u) {
    volatile TtMmTriscMailbox &box = *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(idx);
    box.args[0] = a0;
    box.args[1] = a1;
    box.args[2] = a2;
    box.args[3] = a3;
    box.args[4] = 0u;
    box.command = cmd;
    FENCE();
    const uint32_t seq = box.seq + 1u;
    box.seq = seq;
    FENCE();
    return seq;
}

static inline void trisc_wait(uint32_t idx, uint32_t seq) {
    volatile TtMmTriscMailbox &box = *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(idx);
    while (box.done != seq) {
        FENCE();
    }
}

static inline volatile NcPfNcriscMb &pf_ncrisc_mb() {
    return *(volatile NcPfNcriscMb *)NC_PF_NCRISC_MB_ADDR;
}

static inline uint32_t pf_ncrisc_issue(uint32_t op) {
    volatile NcPfNcriscMb &m = pf_ncrisc_mb();
    m.op = op;
    FENCE();
    const uint32_t seq = m.go + 1u;
    m.go = seq;
    FENCE();
    return seq;
}

static inline void pf_ncrisc_wait(uint32_t seq) {
    volatile NcPfNcriscMb &m = pf_ncrisc_mb();
    while (m.done != seq) {
        FENCE();
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void boot_workers() {
    // Hard Law #1 / NIU_CFG_0 bit-16 invariant: NOC0=1, NOC1=0, packet tag tracking enabled.
    PHYS_WR32(kNoc0 + 0x100u, PHYS_RD32(kNoc0 + 0x100u) | (1u << 16));
    PHYS_WR32(kNoc1 + 0x100u, PHYS_RD32(kNoc1 + 0x100u) & ~(1u << 16));
    PHYS_WR32(kNoc0 + 0x060u, 0xFFFFu);
    PHYS_WR32(kNoc1 + 0x060u, 0xFFFFu);

    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    ten_cfg(0u, 0u);
    for (uint32_t r = 180u; r < 184u; ++r) {
        ten_cfg(r, 0u);
    }
    ten_cfg(2u, 0x00000000u);
    ten_cfg(13u, 0x00000000u);
    ten_cfg(15u, 0x00000000u);
    ten_cfg(18u, 0x00000001u);
    ten_cfg(20u, 0x00000000u);
    ten_cfg(24u, 0x0000FFFFu);
    ten_cfg(28u, 0x00000100u);
    ten_cfg(50u, 0x00000100u);
    ten_cfg(56u, 0x00100000u);
    ten_cfg(57u, 0u);
    ten_cfg(59u, 0x00000100u);
    ten_cfg(68u, 0x00000000u);
    ten_cfg(84u, 0x00400040u);
    ten_cfg(92u, 0x00000000u);
    ten_cfg(113u, 0x00000008u);
    ten_cfg(119u, 0u);
    ten_cfg(120u, uint32_t(DataFormat::BF16));
    ten_cfg(121u, 0x00000003u);
    ten_cfg(209u, 0u);
    ten_cfg(210u, 0u);
    ten_cfg(211u, 0u);

    auto *sp = (volatile uint32_t *)TT_MM_SYNC_ADDR;
    for (uint32_t i = 0u; i < sizeof(TtMmSync) / 4u; ++i) {
        sp[i] = 0u;
    }
    for (uint32_t t = 0u; t < 3u; ++t) {
        auto *mb_t = (volatile uint32_t *)NC_PF_TRISC_MAILBOX(t);
        for (uint32_t i = 0u; i < sizeof(TtMmTriscMailbox) / 4u; ++i) {
            mb_t[i] = 0u;
        }
    }
    auto *mb_m = (volatile uint32_t *)NC_DEC_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(NcDecMailbox) / 4u; ++i) {
        mb_m[i] = 0u;
    }
    auto *mb_nc = (volatile uint32_t *)NC_PF_NCRISC_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(NcPfNcriscMb) / 4u; ++i) {
        mb_nc[i] = 0u;
    }

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();

    PHYS_WR32(kNcriscPc, NC_PF_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, NC_PF_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, NC_PF_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, NC_PF_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    ten_cfg(185u, 0x1Eu);
    FENCE();

    // Release NCRISC + TRISC0..2 from reset (5-RISC prefill substrate!)
    PHYS_WR32(kSoftReset, (sr0 | kSubResetBits) & ~kSubResetBits);
    FENCE();
    while (pf_ncrisc_mb().done != NC_PF_NCRISC_BOOT_MAGIC) {
        FENCE();
    }
    g_trisc_mode = 0u;
}

[[gnu::noinline]] static void ensure_trisc_mode(uint32_t want_mode) {
    if (g_trisc_mode == want_mode) {
        return;
    }
    const uint32_t cmd = (want_mode == 1u) ? TT_MM_TRISC_SETUP : NC_PF_TRISC_MVMUL16_SETUP;
    uint32_t s[3];
    for (uint32_t t = 0u; t < 3u; ++t) {
        s[t] = trisc_issue(t, cmd);
    }
    for (uint32_t t = 0u; t < 3u; ++t) {
        trisc_wait(t, s[t]);
    }
    g_trisc_mode = want_mode;
}

[[gnu::noinline, gnu::optimize("Os")]] static void park_workers() {
    const uint32_t s_nc = pf_ncrisc_issue(NC_PF_NC_OP_STOP);
    uint32_t s[3];
    for (uint32_t t = 0u; t < 3u; ++t) {
        s[t] = trisc_issue(t, TT_MM_TRISC_PARK);
    }
    pf_ncrisc_wait(s_nc);
    for (uint32_t t = 0u; t < 3u; ++t) {
        trisc_wait(t, s[t]);
    }
    PHYS_WR32(kSoftReset, PHYS_RD32(kSoftReset) | kSubResetBits);
    FENCE();
}

// ============================================================================
// Mode A Engine: 3-TRISC + BRISC 2D-Multicast 64x64 Dense GEMM (HiFi2 BFP8)
// ============================================================================
static inline void noc_mcast_setup(uint32_t noc, uint32_t cast_reserve) {
    const uint32_t base = noc + 3u * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd_all(noc);
    PHYS_WR32(base + NOC_CTRL, 0x2u | 0x20u | 0x80u | (4u << 13) | cast_reserve);
    PHYS_WR32(base + NOC_PACKET_TAG, 8u << 10);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, PHYS_RD32(noc + NOC_ID_LOGICAL) & 0xFFFu);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
}

static inline void noc_mcast_send(uint32_t noc, uint32_t rect, uint32_t l1_addr, uint32_t bytes) {
    const uint32_t base = noc + 3u * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd_all(noc);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, l1_addr);
    PHYS_WR32(base + NOC_RET_ADDR_LO, l1_addr);
    PHYS_WR32(base + NOC_RET_ADDR_HI, rect);
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc_mcast_chunked(uint32_t noc, uint32_t rect, uint32_t l1_addr, uint32_t bytes) {
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        noc_mcast_send(noc, rect, l1_addr + off, (rem < 16384u) ? rem : 16384u);
    }
}

struct SideSender {
    bool active = false;
    bool is_a = false;
    uint32_t noc = 0u;
    uint32_t rects[4]{};
    uint32_t receivers = 0u;
    uint32_t self_idx = 0u;
    uint32_t next_t = 0u;
    bool streaming = false;
    uint32_t blocks = 0u;
    uint32_t stagger = 0u;
    uint32_t issued = 0u;
    uint32_t landed = 0u;
    uint32_t cast_idx = 0u;
    uint32_t slot = 0u;
    uint32_t rd_target[8]{};
};

static inline bool all_receivers_free(const volatile TtMmSyncWord *arr, uint32_t count, uint32_t seq, uint32_t need) {
    if (need == 0u) {
        return true;
    }
    FENCE();
    for (uint32_t i = 0u; i < count; ++i) {
        if (!mm_reached(arr[i].value, seq, need)) {
            return false;
        }
    }
    return true;
}

static void pump_sender(const TtMmDesc &mm, SideSender &s, uint32_t seq, uint32_t end_t, uint32_t &rd_issued) {
    if (!s.active || s.next_t >= end_t) {
        return;
    }
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t vc = (s.is_a ? mm.row : mm.col) & 3u;

    if (!s.streaming) {
        const uint32_t need = (s.next_t >= 2u) ? (s.next_t - 1u) : 0u;
        const volatile TtMmSyncWord *free_arr = s.is_a ? sync.a_free : sync.w_free;
        if (!all_receivers_free(free_arr, s.receivers, seq, need)) {
            return;
        }
        const MmStep step = mm_step_info(mm, s.next_t);
        s.streaming = true;
        s.blocks = s.is_a ? step.mc : step.nc;
        // Spread row/col senders uniformly across all 8 DRAM channels (eliminates 4x..8x W bank conflicts!)
        if (s.blocks > 1u) {
            const uint32_t global_b0 = s.is_a ? (mm.m_first + step.m0) : (mm.n_first + step.n0);
            const uint32_t want_ch = ((s.is_a ? mm.row : mm.col) * 3u) & 7u;
            s.stagger = ((want_ch - (global_b0 & 7u)) & 7u) % s.blocks;
        } else {
            s.stagger = 0u;
        }
        s.issued = 0u;
        s.landed = 0u;
        s.cast_idx = 0u;
        s.slot = s.next_t & 1u;
    }

    const MmStep step = mm_step_info(mm, s.next_t);
    const uint32_t id_base = s.is_a ? 0u : 8u;
    const uint32_t id_mask = s.is_a ? 7u : 3u;
    const uint32_t block_bytes = s.is_a ? (mm.step_faces * TT_MM_FACE_BYTES) : mm.w_block_bytes;
    const uint32_t l1_base =
        s.is_a ? (mm.a_slots + s.slot * mm.mb * block_bytes) : (mm.w_slots + s.slot * mm.nb * block_bytes);

    // Disjoint NOC0 IDs (A: 0..7, W: 8..11, a_free: 15); never block inside noc0_read_chunked (< 6 pkts/core)!
    const uint32_t pkts = (block_bytes + 16383u) >> 14;
    const uint32_t max_inf = s.is_a ? ((pkts <= 1u) ? 6u : ((pkts == 2u) ? 3u : 2u))
                                    : ((pkts <= 1u) ? 4u : ((pkts == 2u) ? 3u : 2u));
    while (s.issued < s.blocks && (s.issued - s.landed) < max_inf &&
           (s.issued == s.landed || ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) + pkts) <= 6u)) {
        const uint32_t bi = s.issued;
        uint32_t idx = bi + s.stagger;
        if (idx >= s.blocks) {
            idx -= s.blocks;
        }
        const uint32_t global_b = s.is_a ? (mm.m_first + step.m0 + idx) : (mm.n_first + step.n0 + idx);
        const uint32_t ch = global_b & 7u;
        const uint32_t ch_b = global_b >> 3;
        const uint32_t dram_base = s.is_a ? mm.a_dram_base : mm.w_dram_base;
        const uint32_t dram_off = dram_base + (ch_b * k_steps + step.ks) * block_bytes;
        const uint32_t l1_dst = l1_base + idx * block_bytes;
        const uint32_t id_off = bi & id_mask;
        noc0_read_chunked(mm.dram_noc0[ch], dram_off, l1_dst, block_bytes, id_base + id_off, vc, rd_issued);
        s.rd_target[id_off] = rd_issued;
        ++s.issued;
    }

    // FIFO-race-free landing check: require BOTH kNoc0RdResp >= target AND noc_id_idle!
    while (s.landed < s.issued) {
        const uint32_t ls = s.landed & id_mask;
        if ((int32_t)(PHYS_RD32(kNoc0RdResp) - s.rd_target[ls]) < 0 || !noc_id_idle(kNoc0, id_base + ls)) {
            break;
        }
        ++s.landed;
    }

    while (s.cast_idx < s.landed) {
        uint32_t idx = s.cast_idx + s.stagger;
        if (idx >= s.blocks) {
            idx -= s.blocks;
        }
        const uint32_t l1_src = l1_base + idx * block_bytes;
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (s.rects[r]) {
                noc_mcast_chunked(s.noc, s.rects[r], l1_src, block_bytes);
            }
        }
        ++s.cast_idx;
    }

    if (s.cast_idx == s.blocks) {
        const uint32_t ready_val = mm_tag(seq, s.next_t + 1u);
        volatile TtMmSyncWord &flag = s.is_a ? sync.a_flag[s.slot] : sync.w_flag[s.slot];
        volatile TtMmSyncWord &ready = s.is_a ? sync.a_ready : sync.w_ready;
        flag.value = ready_val;
        ready.value = ready_val;
        FENCE();
        const uint32_t ready_addr =
            TT_MM_SYNC_ADDR + (s.is_a ? offsetof(TtMmSync, a_ready) : offsetof(TtMmSync, w_ready));
        const uint32_t flag_addr = TT_MM_SYNC_ADDR +
                                   (s.is_a ? offsetof(TtMmSync, a_flag) : offsetof(TtMmSync, w_flag)) +
                                   s.slot * sizeof(TtMmSyncWord);
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (s.rects[r]) {
                const uint32_t base = s.noc + 3u * NOC_CMD_BUF_OFFSET;
                noc_wait_cmd_all(s.noc);
                PHYS_WR32(base + NOC_TARG_ADDR_LO, flag_addr);
                PHYS_WR32(base + NOC_RET_ADDR_LO, ready_addr);
                PHYS_WR32(base + NOC_RET_ADDR_HI, s.rects[r]);
                PHYS_WR32(base + NOC_AT_LEN_BE, 16u);
                PHYS_WR32(base + NOC_CMD_CTRL, 1u);
            }
        }
        s.streaming = false;
        ++s.next_t;
    }
}

struct OutWriter {
    bool active = false;
    uint32_t m0 = 0u, mc = 0u, n0 = 0u, nc = 0u;
    uint32_t idx = 0u, done_idx = 0u, total = 0u;
    uint32_t base_t = 0u, pace_steps = 0u, next_macro_allow = 0u;
};

static void pump_out_writer(const TtMmDesc &mm, OutWriter &ow, uint32_t seq, uint32_t freed, uint32_t wr_vc,
                            bool flush) {
    (void)wr_vc;
    if (!ow.active) {
        return;
    }
    while (ow.done_idx < ow.idx && noc_id_idle(kNoc1, 10u + (ow.done_idx & 3u))) {
        ++ow.done_idx;
    }
    uint32_t allow = ow.total;
    if (!flush && ow.pace_steps > 0u) {
        const uint32_t done_steps = (freed > ow.base_t) ? (freed - ow.base_t) : 0u;
        if (done_steps < ow.pace_steps) {
            allow = ((done_steps + 1u) * ow.total + ow.pace_steps - 1u) / ow.pace_steps;
            if (allow > ow.total) {
                allow = ow.total;
            }
        }
    }
    const bool out_f32 = (mm.out_mode & 2u) != 0u;
    const bool out_ablk = (mm.out_mode & 4u) != 0u;
    const uint32_t blk_b = out_f32 ? TT_MM_FP32_BLOCK_BYTES : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t stage_stride =
        (mm.stages == mm.partials && mm_k_steps(mm) > 1u) ? TT_MM_FP32_BLOCK_BYTES : blk_b;
    const uint32_t j_stagger = (!out_ablk && ow.nc > 1u) ? ((mm.row * 3u) % ow.nc) : 0u;
    while (ow.idx < allow && (ow.idx - ow.done_idx) < 4u) {
        const uint32_t j_raw = ow.idx / ow.mc;
        const uint32_t i = ow.idx - j_raw * ow.mc;
        uint32_t j = j_raw + j_stagger;
        if (j >= ow.nc) {
            j -= ow.nc;
        }
        const uint32_t b = i * mm.nb + j;
        const uint32_t gm = mm.m_first + ow.m0 + i;
        const uint32_t gn = mm.n_first + ow.n0 + j;
        uint32_t ch = 0u;
        uint32_t ch_idx = 0u;
        if (out_ablk) {
            ch = gm & 7u;
            ch_idx = (gm >> 3) * mm.n_blocks + gn;
        } else {
            const uint32_t out_idx = gm * mm.n_blocks + gn;
            ch = out_idx & 7u;
            ch_idx = out_idx >> 3;
        }
        const uint32_t dst_addr = mm.o_dram_base + ch_idx * blk_b;
        const uint32_t src_l1 = mm.stages + b * stage_stride;
        // 3-endpoint DRAM spread (dram_noc0[ch]) + static VC (ch & 3u) on NOC1 (Hard Law #1 safe, 3x write BW!)
        noc_write_async(kNoc1, mm.dram_noc0[ch], dst_addr, src_l1, blk_b, 10u + (ow.idx & 3u), true, ch & 3u);
        ++ow.idx;
    }
    while (ow.done_idx < ow.idx && noc_id_idle(kNoc1, 10u + (ow.done_idx & 3u))) {
        ++ow.done_idx;
    }
    if (ow.done_idx == ow.total) {
        ow.active = false;
        if (ow.next_macro_allow) {
            volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
            sync.stages_free.value = mm_tag(seq, ow.next_macro_allow);
            FENCE();
        }
    }
}

// Run 2D-mcast 64x64 GEMM: Out[m_blocks*64, n_blocks*64] = A[m_blocks*64, k_blocks*64] @ W[n_blocks*64, k_blocks*64]^T
// Supports harvested 10-col, 12-col, and native 14-col grids!
// - Skinny-N column folding + skinny-M row folding (`rfold`) engage up to 100% of cores on all shapes.
// - Dst-resident multi-k_step accumulation (`TT_MM_OUT_DST_RESIDENT`) eliminates ALL FP32 partial packs/reloads
//   when `m_macros == 1 && n_macros == 1 && mb * nb <= 2 && k_steps > 1`.
// - In-L1 K_GROUP super-steps (`G = 2..3`) reduce FP32 L1_ACC partial round-trips 2x..3x with 0 extra DRAM.
// - Continuous multi-macro TRISC launch + stages==partials aliasing eliminate inter-macro drain barriers.
[[gnu::noinline]] static void run_gemm64(uint32_t a_dram, uint32_t w_dram, uint32_t o_dram, uint32_t m_blocks,
                                         uint32_t n_blocks, uint32_t k_blocks, uint32_t wfmt_nc,
                                         uint32_t out_mode = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t act_rows = (m_blocks < c.grid_rows) ? m_blocks : c.grid_rows;
    const uint32_t act_cols = (n_blocks < c.grid_cols) ? n_blocks : c.grid_cols;
    uint32_t fold = 1u;
    uint32_t rfold = 1u;
    if (act_cols < c.grid_cols && m_blocks >= 2u * act_rows) {
        const uint32_t max_fold = c.grid_cols / act_cols;
        const uint32_t m_fold = m_blocks / act_rows;
        fold = (max_fold < m_fold) ? max_fold : m_fold;
        if (fold < 1u) {
            fold = 1u;
        }
    } else if (act_rows < c.grid_rows && n_blocks >= 2u * act_cols) {
        const uint32_t max_rfold = c.grid_rows / act_rows;
        const uint32_t n_rfold = n_blocks / act_cols;
        rfold = (max_rfold < n_rfold) ? max_rfold : n_rfold;
        if (rfold < 1u) {
            rfold = 1u;
        }
    }
    const uint32_t used_rows = rfold * act_rows;
    const uint32_t used_cols = fold * act_cols;
    const uint32_t eff_rows = fold * act_rows;
    const uint32_t eff_cols = rfold * act_cols;
    const uint32_t my_r = c.grid_row;
    const uint32_t my_c = c.grid_col;

    ++g_mm_seq;
    if ((g_mm_seq & 0xFFFu) == 0u) {
        ++g_mm_seq;
    }
    const uint32_t seq = g_mm_seq;

    if (my_r < used_rows && my_c < used_cols) {
        ensure_trisc_mode(1u);

        const uint32_t k_faces = k_blocks * 4u;
        const uint32_t base_sf = pf_gemm64_step_faces(k_blocks);
        const uint32_t base_ks = k_faces / base_sf;
        const uint32_t w_format = (wfmt_nc == NC_WFMT_BFP4) ? TT_MM_FMT_BFP4 : TT_MM_FMT_BFP8;
        const uint32_t phases = (w_format == TT_MM_FMT_BFP4) ? 1u : 2u; // HiFi2 for BFP8!
        const uint32_t base_w_bb = mm_w_block_bytes(w_format, base_sf);
        const uint32_t base_a_bb = base_sf * TT_MM_FACE_BYTES;
        const uint32_t stage_blk_b = ((out_mode & 2u) != 0u) ? TT_MM_FP32_BLOCK_BYTES : TT_MM_BF16_BLOCK_BYTES;

        const uint32_t m_per_row = (m_blocks + eff_rows - 1u) / eff_rows;
        const uint32_t min_m_count = m_blocks / eff_rows;
        const uint32_t n_per_col = (n_blocks + eff_cols - 1u) / eff_cols;
        const uint32_t min_n_count = n_blocks / eff_cols;

        const uint32_t step_faces = base_sf;
        const uint32_t k_steps_est = base_ks;
        const uint32_t w_block_bytes = base_w_bb;
        const uint32_t a_block_bytes = base_a_bb;
        const uint32_t partial_blk_b = (k_steps_est > 1u) ? TT_MM_FP32_BLOCK_BYTES : 0u;

        uint32_t mb = 1u;
        uint32_t nb = 1u;
        bool best_valid = false;
        uint32_t best_macros = ~0u;
        uint32_t best_area = ~0u;
        uint64_t best_dram = ~uint64_t(0u);
        for (uint32_t m_b = 1u; m_b <= m_per_row; ++m_b) {
            if (2u * m_b * step_faces > 1024u) {
                continue;
            }
            const uint32_t mmac = (m_per_row + m_b - 1u) / m_b;
            if (mmac > 1u && mmac > min_m_count) {
                continue;
            }
            for (uint32_t n_b = 1u; n_b <= n_per_col; ++n_b) {
                const uint32_t nmac = (n_per_col + n_b - 1u) / n_b;
                if (nmac > 1u && (nmac - 1u) * n_b >= min_n_count) {
                    continue;
                }
                const bool alias = (mmac == 1u && nmac == 1u && partial_blk_b > 0u);
                const uint32_t a_s = TT_MM_DATA_ADDR;
                const uint32_t w_s = a_s + 2u * m_b * a_block_bytes;
                const uint32_t p_s = (w_s + 2u * n_b * w_block_bytes + 63u) & ~63u;
                const uint32_t end = p_s + m_b * n_b * (partial_blk_b + (alias ? 0u : stage_blk_b));
                if (end > 0x157000u) {
                    continue;
                }
                const uint32_t w_ch_pen = (nmac > 1u && n_b <= 4u && (n_per_col & 7u) == 0u) ? 2u : 1u;
                const uint64_t dram_cost =
                    uint64_t(nmac) * uint64_t(m_blocks) * uint64_t(base_a_bb) +
                    uint64_t(w_ch_pen) * uint64_t(mmac) * uint64_t(n_blocks) * uint64_t(base_w_bb);
                const uint32_t mac = mmac * nmac;
                const uint32_t area = m_b * n_b;
                if (!best_valid || dram_cost < best_dram ||
                    (dram_cost == best_dram && (mac < best_macros || (mac == best_macros && area < best_area)))) {
                    best_valid = true;
                    mb = m_b;
                    nb = n_b;
                    best_macros = mac;
                    best_area = area;
                    best_dram = dram_cost;
                }
            }
        }
        const uint32_t m_macros = (m_per_row + mb - 1u) / mb;
        const uint32_t n_macros = (n_per_col + nb - 1u) / nb;
        const uint32_t a_slots = TT_MM_DATA_ADDR;
        const uint32_t w_slots = a_slots + 2u * mb * a_block_bytes;
        const uint32_t partials = (w_slots + 2u * nb * w_block_bytes + 63u) & ~63u;
        const uint32_t stages =
            (m_macros == 1u && n_macros == 1u && partial_blk_b > 0u) ? partials : (partials + mb * nb * partial_blk_b);

        const uint32_t rsub = my_r / act_rows;
        const uint32_t local_r = my_r - rsub * act_rows;
        const uint32_t row_base = rsub * act_rows;
        const uint32_t sub_id = my_c / act_cols;
        const uint32_t local_c = my_c - sub_id * act_cols;
        const uint32_t col_base = sub_id * act_cols;
        const uint32_t eff_r = sub_id * act_rows + local_r;
        const uint32_t eff_c = rsub * act_cols + local_c;

        const uint32_t my_x = c.col_x[my_c];
        const uint32_t my_y = c.row_y[my_r];
        const uint32_t coord = my_x | (my_y << 6);
        const uint32_t a_sender_c = col_base + (local_r % act_cols);
        const uint32_t a_sender = c.col_x[a_sender_c] | (my_y << 6);
        const uint32_t w_sender_r = row_base + ((local_c + (act_rows >> 1)) % act_rows);
        const uint32_t w_sender = my_x | (c.row_y[w_sender_r] << 6);

        TtMmDesc mm{};
        mm.go = seq;
        mm.iters = 1u;
        mm.write_output = 1u;
        mm.row = local_r;
        mm.col = local_c;
        mm.rows = act_rows;
        mm.cols = act_cols;
        mm.self = coord;
        mm.a_sender = a_sender;
        mm.w_sender = w_sender;
        if (a_sender == coord && act_cols > 1u) {
            uint32_t ri = 0u;
            uint32_t run_beg = c.col_x[col_base];
            uint32_t run_end = run_beg;
            for (uint32_t ci = 1u; ci <= act_cols; ++ci) {
                const uint32_t nx = (ci < act_cols) ? c.col_x[col_base + ci] : 0xFFFFu;
                if (ci < act_cols && nx == run_end + 1u) {
                    run_end = nx;
                } else {
                    if (!(run_beg == run_end && run_beg == my_x) && ri < 4u) {
                        mm.a_rects[ri++] = (run_beg << 12) | (my_y << 18) | run_end | (my_y << 6);
                    }
                    run_beg = nx;
                    run_end = nx;
                }
            }
        }
        if (w_sender == coord && act_rows > 1u) {
            mm.w_rect = (my_x << 12) | (c.row_y[row_base + act_rows - 1u] << 18) | my_x | (c.row_y[row_base] << 6);
        }
        mm.cast_reserve = c.is_silicon ? 0u : 0x100u;
        mm.m_blocks = m_blocks;
        mm.n_blocks = n_blocks;
        mm.k_faces = k_faces;
        mm.step_faces = step_faces;
        mm.m_first = mm_split_first(m_blocks, eff_rows, eff_r);
        mm.m_count = mm_split_first(m_blocks, eff_rows, eff_r + 1u) - mm.m_first;
        mm.n_first = mm_split_first(n_blocks, eff_cols, eff_c);
        mm.n_count = mm_split_first(n_blocks, eff_cols, eff_c + 1u) - mm.n_first;
        mm.mb = mb;
        mm.nb = nb;
        mm.m_macros = m_macros;
        mm.n_macros = n_macros;
        mm.w_format = w_format;
        mm.phases = phases;
        mm.w_block_bytes = w_block_bytes;
        mm.a_slots = a_slots;
        mm.w_slots = w_slots;
        mm.partials = partials;
        mm.stages = stages;
        mm.a_dram_base = a_dram;
        mm.w_dram_base = w_dram;
        mm.o_dram_base = o_dram;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            mm.dram_noc0[ch] = c.dram_noc0[ch];
            mm.dram_noc1[ch] = c.dram_noc1[ch];
        }
        mm.out_mode = out_mode & 0xFFu;

        // Publish descriptor to TT_MM_DESC_ADDR for TRISC0/1/2
        {
            const auto *src = (const uint32_t *)&mm;
            auto *dst = (volatile uint32_t *)TT_MM_DESC_ADDR;
            for (uint32_t i = 0u; i < sizeof(TtMmDesc) / 4u; ++i) {
                dst[i] = src[i];
            }
            FENCE();
        }

        // Configure Tensix ALU/Unpacker1 for 64x64 mode
        const uint32_t wfmt_hw = (w_format == TT_MM_FMT_BFP4) ? uint32_t(DataFormat::BFP4) : uint32_t(DataFormat::BFP8);
        const uint32_t bf16 = uint32_t(DataFormat::BF16);
        ten_cfg(1u, (wfmt_hw << 17) | (bf16 << 21) | (uint32_t(DataFormat::FP32) << 25) | (1u << 29));
        ten_cfg(12u, 64u << 16);
        ten_cfg(18u, 1u);
        ten_cfg(68u, 0u);
        ten_cfg(71u, 0u);
        ten_cfg(112u, (1024u << 16) | 0x10u | bf16);
        ten_cfg(113u, 0x08u);
        ten_cfg(120u, bf16);
        ten_cfg(121u, 0x03u);
        ten_cfg(uint32_t(L1Base::Unpack1), mm.a_slots / 16u - 1u);
        FENCE();

        const uint32_t k_steps = mm_k_steps(mm);
        const uint32_t macros = mm.m_macros * mm.n_macros;
        const uint32_t total_steps = macros * k_steps;
        volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;

        noc_mcast_setup(kNoc0, mm.cast_reserve);
        noc_mcast_setup(kNoc1, mm.cast_reserve);

        SideSender a_send{};
        a_send.active = (mm.a_sender == mm.self);
        a_send.is_a = true;
        a_send.noc = kNoc0;
        for (uint32_t r = 0u; r < 4u; ++r) {
            a_send.rects[r] = mm.a_rects[r];
        }
        a_send.receivers = mm.cols;
        a_send.self_idx = mm.col;

        SideSender w_send{};
        w_send.active = (mm.w_sender == mm.self);
        w_send.is_a = false;
        w_send.noc = kNoc1;
        w_send.rects[0] = mm.w_rect;
        w_send.receivers = mm.rows;
        w_send.self_idx = mm.row;

        volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + TT_MM_UNPACKED_GPR * 4u);
        *unpacked_gpr = TT_MM_SEQ_MASK;
        sync.stages_free.value = mm_tag(seq, 1u);
        sync.out_ready.value = 0u;
        FENCE();

        uint32_t freed = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        const uint32_t wr_vc = (mm.row + mm.col) & 3u;
        OutWriter ow{};

        // Continuous multi-macro launch whenever every non-last macro has >= 2 output blocks (exact semaphore return).
        bool continuous_macros = (macros == 1u);
        if (!continuous_macros) {
            continuous_macros = true;
            for (uint32_t m = 0u; m + 1u < macros; ++m) {
                const MmStep st = mm_step_info(mm, m * k_steps);
                if (st.mc * st.nc < 2u) {
                    continuous_macros = false;
                    break;
                }
            }
        }

        auto pump_freed = [&]() {
            const uint32_t u = *unpacked_gpr & TT_MM_SEQ_MASK;
            if (u != TT_MM_SEQ_MASK && u >= freed) {
                freed = u + 1u;
                const uint32_t free_val = mm_tag(seq, freed);
                if (a_send.active) {
                    sync.a_free[mm.col].value = free_val;
                } else {
                    sync.free_scratch[0].value = free_val;
                    FENCE();
                    noc_write_async(kNoc0, mm.a_sender,
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, a_free) + mm.col * sizeof(TtMmSyncWord),
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, free_scratch), 16u, 15u, false, wr_vc);
                }
                if (w_send.active) {
                    sync.w_free[mm.row].value = free_val;
                } else {
                    sync.free_scratch[1].value = free_val;
                    FENCE();
                    noc_write_async(kNoc1, mm.w_sender,
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, w_free) + mm.row * sizeof(TtMmSyncWord),
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, free_scratch) + sizeof(TtMmSyncWord), 16u, 9u,
                                    false, wr_vc);
                }
            }
        };

        if (continuous_macros) {
            const uint32_t s_init = trisc_issue(0u, TT_MM_TRISC_MACRO_INIT);
            trisc_wait(0u, s_init);

            const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_RUN, seq, 0u, total_steps, 0u);
            const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_RUN, seq, 0u, total_steps, 0u);
            const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_RUN, seq, 0u, total_steps, 0u);

            uint32_t out_macro = 0u;
            auto maybe_start_ow = [&]() {
                if (!ow.active && out_macro < macros && mm_reached(sync.out_ready.value, seq, out_macro + 1u)) {
                    const uint32_t mt0 = out_macro * k_steps;
                    const MmStep step = mm_step_info(mm, mt0);
                    ow.active = true;
                    ow.m0 = step.m0;
                    ow.mc = step.mc;
                    ow.n0 = step.n0;
                    ow.nc = step.nc;
                    ow.idx = 0u;
                    ow.done_idx = 0u;
                    ow.total = step.mc * step.nc;
                    ow.base_t = mt0 + k_steps;
                    ow.pace_steps = (out_macro + 1u < macros && k_steps > 2u) ? (k_steps - 2u) : 0u;
                    ow.next_macro_allow = (out_macro + 1u < macros) ? (out_macro + 2u) : 0u;
                    ++out_macro;
                }
            };

            while (freed < total_steps) {
                pump_sender(mm, a_send, seq, total_steps, rd_issued);
                pump_sender(mm, w_send, seq, total_steps, rd_issued);
                maybe_start_ow();
                pump_out_writer(mm, ow, seq, freed, wr_vc, false);
                pump_freed();
            }

            volatile TtMmTriscMailbox &m0 = *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(0u);
            volatile TtMmTriscMailbox &m1 = *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(1u);
            volatile TtMmTriscMailbox &m2 = *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(2u);
            while (m0.done != s0 || m1.done != s1 || m2.done != s2) {
                pump_sender(mm, a_send, seq, total_steps, rd_issued);
                pump_sender(mm, w_send, seq, total_steps, rd_issued);
                maybe_start_ow();
                pump_out_writer(mm, ow, seq, freed, wr_vc, true);
                FENCE();
            }
            while (out_macro < macros || ow.active) {
                maybe_start_ow();
                pump_out_writer(mm, ow, seq, freed, wr_vc, true);
            }
        } else {
            for (uint32_t macro = 0u; macro < macros; ++macro) {
                const uint32_t t0 = macro * k_steps;
                const uint32_t t1 = t0 + k_steps;

                const uint32_t s_init = trisc_issue(0u, TT_MM_TRISC_MACRO_INIT);
                trisc_wait(0u, s_init);

                const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);
                const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);
                const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);

                while (freed < t1) {
                    pump_sender(mm, a_send, seq, total_steps, rd_issued);
                    pump_sender(mm, w_send, seq, total_steps, rd_issued);
                    pump_out_writer(mm, ow, seq, freed, wr_vc, false);
                    pump_freed();
                }

                volatile TtMmTriscMailbox &m0 = *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(0u);
                volatile TtMmTriscMailbox &m1 = *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(1u);
                volatile TtMmTriscMailbox &m2 = *(volatile TtMmTriscMailbox *)NC_PF_TRISC_MAILBOX(2u);
                while (m0.done != s0 || m1.done != s1 || m2.done != s2) {
                    pump_sender(mm, a_send, seq, total_steps, rd_issued);
                    pump_sender(mm, w_send, seq, total_steps, rd_issued);
                    pump_out_writer(mm, ow, seq, freed, wr_vc, true);
                    FENCE();
                }

                const MmStep step = mm_step_info(mm, t0);
                ow.active = true;
                ow.m0 = step.m0;
                ow.mc = step.mc;
                ow.n0 = step.n0;
                ow.nc = step.nc;
                ow.idx = 0u;
                ow.done_idx = 0u;
                ow.total = step.mc * step.nc;
                ow.base_t = t1;
                ow.pace_steps = (macro + 1u < macros && k_steps > 2u) ? (k_steps - 2u) : 0u;
                ow.next_macro_allow = (macro + 1u < macros) ? (macro + 2u) : 0u;
                if (macro + 1u == macros) {
                    while (ow.active) {
                        pump_out_writer(mm, ow, seq, freed, wr_vc, true);
                    }
                }
            }
        }

        while ((a_send.active && a_send.next_t < total_steps) || (w_send.active && w_send.next_t < total_steps)) {
            pump_sender(mm, a_send, seq, total_steps, rd_issued);
            pump_sender(mm, w_send, seq, total_steps, rd_issued);
        }
        if (a_send.active) {
            while (!all_receivers_free(sync.a_free, mm.cols, seq, total_steps)) {
            }
        } else {
            while (!noc_id_idle(kNoc0, 15u)) {
            }
        }
        if (w_send.active) {
            while (!all_receivers_free(sync.w_free, mm.rows, seq, total_steps)) {
            }
        } else {
            while (!noc_id_idle(kNoc1, 9u)) {
            }
        }
    }
    sync_chip();
}

// ============================================================================
// Mode B Engine: Local 16-Row Single-Copy Strip MVMUL (ZERO inter-core barriers!)
// Used for barrier-free 120-core 512-expert MoE + optional last-token LM head!
// ============================================================================
static inline void tile_x_to_pf_l1(const uint16_t *src_rm, uint32_t m_rows, uint32_t K) {
    auto *dst = (uint16_t *)NC_PF_X_ACT_ADDR;
    if (m_rows == 1u) {
        const auto *s32 = (const uint32_t *)src_rm;
        auto *d32 = (uint32_t *)dst;
        for (uint32_t k = 0u; k < (K >> 1); ++k) {
            d32[k] = s32[k];
        }
        FENCE();
        return;
    }
    const uint32_t k_tiles = K >> 4;
    const uint32_t rg = (m_rows + 7u) >> 3;
    for (uint32_t g = 0u; g < rg; ++g) {
        const uint32_t r0 = g << 3;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            uint16_t *td = dst + (g * k_tiles + kt) * 128u;
            for (uint32_t lr = 0u; lr < 8u; ++lr) {
                const uint32_t r = r0 + lr;
                auto *dr = (uint32_t *)(td + lr * 16u);
                if (r < m_rows) {
                    const auto *sr = (const uint32_t *)(src_rm + r * K + (kt << 4));
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        dr[c] = sr[c];
                    }
                } else {
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        dr[c] = 0u;
                    }
                }
            }
        }
    }
    FENCE();
}

static inline void setup_mvmul16_cfg(uint32_t wfmt, uint32_t m_rows, bool bf16_out = false) {
    const uint32_t wf = (wfmt == NC_WFMT_BFP4) ? uint32_t(DataFormat::BFP4) : uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t out_df = bf16_out ? bf16 : fp32;
    const bool row1 = (m_rows == 1u);

    ten_cfg(1u, (wf << 17) | (bf16 << 21) | (out_df << 25) | (1u << 29));
    ten_cfg(12u, (bf16_out ? 32u : 64u) << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, bf16_out ? 0x00000551u : 0x00000001u);
    ten_cfg(71u, 0u);
    ten_cfg(72u, wf | (1u << 8));
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    ten_cfg(112u, ((row1 ? 64u : 512u) << 16) | 0x10u | bf16);
    ten_cfg(113u, 0x08u);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
}

// Run local single-core MVMUL over `n_strips` strips of a single-copy matrix (`w_dram_base`, rotated `(s+rot)&7`),
// using `NC_PF_X_ACT_ADDR` ALREADY tiled in local L1!
// act_mode: 0 = FP32, 1 = SFPU clamped_relu2 -> RNE BF16 (32 B/row), 2 = SFPU row_scale -> FP32 (64 B/row),
//           3 = SFPU RNE BF16 (32 B/row).
// Calls `on_strip(uint32_t global_s, const float *out_ptr)` for each completed strip.
template <typename OnStripFn>
static void run_local_mvmul16(uint32_t w_dram_base, uint32_t strip_first, uint32_t strip_step, uint32_t my_strips,
                              uint32_t k_tiles, uint32_t wfmt, uint32_t m_rows, uint32_t rot, OnStripFn &&on_strip,
                              uint32_t act_mode = 0u, const float *row_scales = nullptr, uint32_t x_l1_base = 0u) {
    if (my_strips == 0u) {
        return;
    }
    ensure_trisc_mode(2u);
    setup_mvmul16_cfg(wfmt, m_rows, act_mode == 1u || act_mode == 3u);

    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);
    const uint32_t x_grp_b = k_tiles * 256u;

    volatile NcDecMailbox &m = mvmul_mb();
    const uint32_t mseq = ++g_mvmul_seq;
    m.go = mseq;
    m.cmd = NC_WCMD_MVMUL;
    m.num_strips = my_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.m_rows = m_rows;
    m.row_groups = rg;
    m.x_grp_bytes = x_grp_b;
    m.out_mode = 0u;
    m.act_mode = act_mode;
    m.x_l1_base = x_l1_base;
    if (act_mode == 2u && row_scales != nullptr) {
        const uint32_t mr_pad = (m_rows == 1u) ? 1u : (rg * 8u);
        for (uint32_t j = 0u; j < mr_pad; ++j) {
            m.row_scale[j] = (j < m_rows) ? row_scales[j] : 0.0f;
        }
    }
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    FENCE();

    const uint32_t s0 = trisc_issue(0u, NC_PF_TRISC_MVMUL16_RUN);
    const uint32_t s1 = trisc_issue(1u, NC_PF_TRISC_MVMUL16_RUN);
    const uint32_t s2 = trisc_issue(2u, NC_PF_TRISC_MVMUL16_RUN);

    const uint32_t vc = c.core_rank & 3u;
    uint32_t w_issued = 0u, w_landed = 0u, out_done = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    const uint32_t max_w_inf = (strip_b > 32768u) ? 2u : 3u;
    uint32_t slot_rd_target[NC_DEC_W_RING_SLOTS]{};

    while (w_landed < my_strips || out_done < my_strips) {
        while (w_issued < my_strips && (w_issued - w_landed) < max_w_inf &&
               (w_issued - m.w_free) < NC_DEC_W_RING_SLOTS) {
            const uint32_t global_s = strip_first + w_issued * strip_step;
            const uint32_t ch = (global_s + rot) & 7u;
            const uint32_t ch_slot = global_s >> 3;
            const uint32_t slot = w_issued & (NC_DEC_W_RING_SLOTS - 1u);
            noc0_read_chunked(c.dram_noc0[ch], w_dram_base + ch_slot * strip_b,
                              NC_PF_W_RING_ADDR + slot * NC_DEC_W_RING_STRIDE, strip_b, slot, vc, rd_issued);
            slot_rd_target[slot] = rd_issued;
            ++w_issued;
        }
        while (w_landed < w_issued) {
            const uint32_t lslot = w_landed & (NC_DEC_W_RING_SLOTS - 1u);
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lslot]) < 0 || !noc_id_idle(kNoc0, lslot)) {
                break;
            }
            ++w_landed;
            m.w_ready = w_landed;
            FENCE();
        }
        while (out_done < my_strips && m.out_ready > out_done) {
            const uint32_t oslot = out_done & (NC_DEC_OUT_RING_SLOTS - 1u);
            const auto *out_f = (const float *)(NC_PF_OUT_RING_ADDR + oslot * NC_DEC_OUT_RING_STRIDE);
            on_strip(strip_first + out_done * strip_step, out_f);
            ++out_done;
            m.out_free = out_done;
            FENCE();
        }
    }

    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
}

// Same 3-TRISC MVMUL16 engine when my_strips (<= 4) are ALREADY multicast into NC_PF_W_RING_ADDR (0 DRAM reads!)
template <typename OnStripFn>
static void run_local_mvmul16_l1(uint32_t strip_first, uint32_t my_strips, uint32_t k_tiles, uint32_t wfmt,
                                 uint32_t m_rows, OnStripFn &&on_strip) {
    if (my_strips == 0u) {
        return;
    }
    ensure_trisc_mode(2u);
    setup_mvmul16_cfg(wfmt, m_rows);

    const uint32_t rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);
    volatile NcDecMailbox &m = mvmul_mb();
    const uint32_t mseq = ++g_mvmul_seq;
    m.go = mseq;
    m.cmd = NC_WCMD_MVMUL;
    m.num_strips = my_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.m_rows = m_rows;
    m.row_groups = rg;
    m.x_grp_bytes = k_tiles * 256u;
    m.out_mode = 0u;
    m.act_mode = 0u;
    m.x_l1_base = 0u;
    m.w_ready = my_strips; // ALL strips ALREADY resident in NC_PF_W_RING_ADDR[0..my_strips-1]!
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    FENCE();

    const uint32_t s0 = trisc_issue(0u, NC_PF_TRISC_MVMUL16_RUN);
    const uint32_t s1 = trisc_issue(1u, NC_PF_TRISC_MVMUL16_RUN);
    const uint32_t s2 = trisc_issue(2u, NC_PF_TRISC_MVMUL16_RUN);

    uint32_t out_done = 0u;
    while (out_done < my_strips) {
        if (m.out_ready > out_done) {
            const uint32_t oslot = out_done & (NC_DEC_OUT_RING_SLOTS - 1u);
            const auto *out_f = (const float *)(NC_PF_OUT_RING_ADDR + oslot * NC_DEC_OUT_RING_STRIDE);
            on_strip(strip_first + out_done, out_f);
            ++out_done;
            m.out_free = out_done;
            FENCE();
        }
    }

    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
}

static uint32_t g_dsa_op_seq = 0u;

static inline volatile NcTensixOpDesc &dsa_op_desc() {
    return *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
}

static inline void pf_launch_dsa_op(uint32_t trisc_cmd, uint32_t &s0, uint32_t &s1, uint32_t &s2) {
    if (g_trisc_mode != 3u) {
        ensure_trisc_mode(2u);
        g_trisc_mode = 3u;
    }
    volatile NcTensixOpDesc &d = dsa_op_desc();
    d.op = ++g_dsa_op_seq;
    d.w_ready = 0u;
    d.w_free = 0u;
    FENCE();
    s0 = trisc_issue(0u, trisc_cmd);
    s1 = trisc_issue(1u, trisc_cmd);
    s2 = trisc_issue(2u, trisc_cmd);
}

static inline void pf_wait_dsa_op(uint32_t s0, uint32_t s1, uint32_t s2) {
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
}

static uint32_t g_gdp_op_seq = 0u;

static inline volatile NcGdpOpDesc &gdp_op_desc() {
    return *(volatile NcGdpOpDesc *)NC_GDP_OP_ADDR;
}

static inline void pf_launch_gdp_op(uint32_t trisc_cmd, uint32_t &s0, uint32_t &s1, uint32_t &s2) {
    if (g_trisc_mode != 3u) {
        ensure_trisc_mode(2u);
        g_trisc_mode = 3u;
    }
    volatile NcGdpOpDesc &d = gdp_op_desc();
    d.sem_init_done = 0u;
    d.op = ++g_gdp_op_seq;
    d.w_ready = 0u;
    d.w_free = 0u;
    d.o_ready = 0u;
    d.o_free = 0u;
    FENCE();
    s0 = trisc_issue(0u, trisc_cmd);
    s1 = trisc_issue(1u, trisc_cmd);
    s2 = trisc_issue(2u, trisc_cmd);
}

static inline void pf_wait_gdp_op(uint32_t s0, uint32_t s1, uint32_t s2) {
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
}

static inline void gdp_noc0_drain(uint32_t rd_issued) {
    while (PHYS_RD32(kNoc0RdResp) != rd_issued) {
    }
    FENCE();
}

static inline void gdp_noc1_write_chunked(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                          uint32_t vc, uint32_t &wr_issued) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 3u) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        ++wr_issued;
        off += ch;
    }
}

static inline void gdp_noc1_drain(uint32_t wr_issued) {
    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
    }
    FENCE();
}

static inline void noc0_l1_write_async(uint32_t self_coord, uint32_t dst_coord, uint32_t dst_l1, uint32_t src_l1,
                                       uint32_t bytes, uint32_t vc, uint32_t &wr_issued) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 7u) {
    }
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    ++wr_issued;
}

static inline void noc0_l1_drain(uint32_t wr_issued) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    while (PHYS_RD32(kNoc0WrAck) != wr_issued) {
    }
    FENCE();
}

static inline void pf_run_vec_op(uint32_t trisc_cmd) {
    if (g_trisc_mode != 3u) {
        ensure_trisc_mode(2u);
        g_trisc_mode = 3u;
    }
    volatile NcVecOpDesc &d = pf_vec_desc();
    d.op = ++g_vec_op_seq;
    FENCE();
    const uint32_t s0 = trisc_issue(0u, trisc_cmd);
    const uint32_t s1 = trisc_issue(1u, trisc_cmd);
    const uint32_t s2 = trisc_issue(2u, trisc_cmd);
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
    FENCE();
}

// ============================================================================
// Prefill-Only High-Reuse MoE GEMM & Sequence-Parallel 4-Face SFPU Dispatch
// ============================================================================
static uint32_t g_pf_op_seq = 0u;

static inline volatile NcPfMoeGemmDesc &pf_moe_gemm_desc() {
    return *(volatile NcPfMoeGemmDesc *)NC_PF_OP_ADDR;
}

static inline volatile NcPfSpDesc &pf_sp_desc() {
    return *(volatile NcPfSpDesc *)NC_PF_OP_ADDR;
}

static inline void setup_moe_gemm_cfg(uint32_t wfmt, bool bf16_out) {
    const uint32_t wf = (wfmt == NC_WFMT_BFP4) ? uint32_t(DataFormat::BFP4) : uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    const uint32_t out_df = bf16_out ? bf16 : fp32;

    ten_cfg(1u, (wf << 17) | (bf16 << 21) | (out_df << 25) | (1u << 29));
    ten_cfg(12u, (bf16_out ? 32u : 64u) << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, bf16_out ? 0x00000551u : 0x00000001u);
    ten_cfg(71u, 0u);
    ten_cfg(72u, wf | (1u << 8));
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    ten_cfg(112u, (512u << 16) | 0x10u | bf16);
    ten_cfg(113u, 0x08u);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
}

struct PfMoeGemmHandle {
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    uint32_t s2 = 0u;
    bool active = false;
};

// High-reuse single-unpack-W MoE GEMM (up to m_rows <= 128, rg <= 16) with TRISC2 direct-pack!
// Launches TRISC0..2 and streams ALL W strips into w_ring_base (polled via pipelined TT_MM_UNPACKED_GPR),
// then returns immediately after w_landed == num_strips so BRISC can overlap next-job z_lat prefetch + NCRISC
// while TRISC0/1/2 finish the trailing strips! Call finish_local_moe_gemm(h) before reading out_l1_base.
[[gnu::noinline, maybe_unused]] static PfMoeGemmHandle start_local_moe_gemm(
    uint32_t w_dram_base, uint32_t num_strips, uint32_t k_tiles, uint32_t wfmt, uint32_t m_rows, uint32_t rot,
    uint32_t act_mode, uint32_t out_mode, uint32_t x_l1_base, uint32_t out_l1_base, uint32_t out_s_stride,
    uint32_t row_scales_l1 = 0u, uint32_t w_ring_base = NC_PF_W_RING_ADDR,
    uint32_t w_ring_stride = NC_DEC_W_RING_STRIDE) {
    PfMoeGemmHandle h{};
    if (num_strips == 0u || m_rows == 0u) {
        return h;
    }
    if (g_trisc_mode != 4u) {
        ensure_trisc_mode(2u);
        g_trisc_mode = 4u;
    }
    const bool bf16_out = (act_mode == 1u || act_mode == 3u || act_mode == 4u);
    setup_moe_gemm_cfg(wfmt, bf16_out);

    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t rg = (m_rows + 7u) >> 3;

    volatile NcPfMoeGemmDesc &d = pf_moe_gemm_desc();
    const uint32_t seq = ++g_pf_op_seq;
    d.go = seq;
    d.num_strips = num_strips;
    d.k_tiles = k_tiles;
    d.wfmt = wfmt;
    d.m_rows = m_rows;
    d.rg = rg;
    d.act_mode = act_mode;
    d.out_mode = out_mode;
    d.x_l1_base = x_l1_base;
    d.out_l1_base = out_l1_base;
    d.out_s_stride = out_s_stride;
    d.scales_l1 = row_scales_l1;
    d.w_ring_base = w_ring_base;
    d.w_ring_stride = w_ring_stride;
    d.w_ready = 0u;
    d.w_free = 0u;
    d.sem_init_done = 0u;
    FENCE();

    h.s0 = trisc_issue(0u, NC_PF_TRISC_MOE_GEMM);
    h.s1 = trisc_issue(1u, NC_PF_TRISC_MOE_GEMM);
    h.s2 = trisc_issue(2u, NC_PF_TRISC_MOE_GEMM);
    h.active = true;

    // Wait for TRISC0 to zero TT_MM_UNPACKED_GPR before polling it!
    while (d.sem_init_done != seq) {
        FENCE();
    }
    volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + TT_MM_UNPACKED_GPR * 4u);

    const uint32_t vc = c.core_rank & 3u;
    uint32_t w_issued = 0u, w_landed = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    // Hard Law #1: strip_b <= 16 KiB => 1 packet/strip -> 4 in-flight (< 8!); > 16 KiB => 2 packets -> 3 in-flight (<= 6 < 8!).
    const uint32_t max_w_inf = (strip_b > 16384u) ? 3u : 4u;
    uint32_t slot_rd_target[NC_DEC_W_RING_SLOTS]{};

    while (w_landed < num_strips) {
        const uint32_t w_free_now = (*unpacked_gpr) & 0xFFFFu;
        while (w_issued < num_strips && (w_issued - w_landed) < max_w_inf &&
               (w_issued - w_free_now) < NC_DEC_W_RING_SLOTS) {
            const uint32_t ch = (w_issued + rot) & 7u;
            const uint32_t ch_slot = w_issued >> 3;
            const uint32_t slot = w_issued & (NC_DEC_W_RING_SLOTS - 1u);
            noc0_read_chunked(c.dram_noc0[ch], w_dram_base + ch_slot * strip_b, w_ring_base + slot * w_ring_stride,
                              strip_b, slot, vc, rd_issued);
            slot_rd_target[slot] = rd_issued;
            ++w_issued;
        }
        while (w_landed < w_issued) {
            const uint32_t lslot = w_landed & (NC_DEC_W_RING_SLOTS - 1u);
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lslot]) < 0 || !noc_id_idle(kNoc0, lslot)) {
                break;
            }
            ++w_landed;
            d.w_ready = w_landed;
            FENCE();
        }
    }
    return h;
}

static inline void finish_local_moe_gemm(const PfMoeGemmHandle &h) {
    if (!h.active) {
        return;
    }
    trisc_wait(0u, h.s0);
    trisc_wait(1u, h.s1);
    trisc_wait(2u, h.s2);
    FENCE();
}

[[gnu::noinline, maybe_unused]] static void run_local_moe_gemm(uint32_t w_dram_base, uint32_t num_strips,
                                                               uint32_t k_tiles, uint32_t wfmt, uint32_t m_rows,
                                                               uint32_t rot, uint32_t act_mode, uint32_t out_mode,
                                                               uint32_t x_l1_base, uint32_t out_l1_base,
                                                               uint32_t out_s_stride, uint32_t row_scales_l1 = 0u,
                                                               uint32_t w_ring_base = NC_PF_W_RING_ADDR,
                                                               uint32_t w_ring_stride = NC_DEC_W_RING_STRIDE) {
    const PfMoeGemmHandle h =
        start_local_moe_gemm(w_dram_base, num_strips, k_tiles, wfmt, m_rows, rot, act_mode, out_mode, x_l1_base,
                             out_l1_base, out_s_stride, row_scales_l1, w_ring_base, w_ring_stride);
    finish_local_moe_gemm(h);
}

static inline void setup_moe_gemm_mt_cfg(uint32_t wfmt, bool bf16_out) {
    const uint32_t wf = (wfmt == NC_WFMT_BFP4) ? uint32_t(DataFormat::BFP4) : uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);

    // Match run_gemm64 / trisc_mm pack_block: Dst is always FP32 (cfg[1] out_df=FP32, cfg[12]=64<<16),
    // and cfg[70] selects Packer conversion (0x051u = FP32->BF16, 0x001u = FP32->FP32).
    ten_cfg(1u, (wf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, bf16_out ? 0x00000051u : 0x00000001u);
    ten_cfg(71u, 0u);
    ten_cfg(72u, wf | (1u << 8));
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    ten_cfg(112u, (1024u << 16) | 0x10u | bf16);
    ten_cfg(113u, 0x08u);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
}

// 8/16-slot W_RING multi-buffered 4-strip x 64-row multi-tile grouped-MoE GEMM (NC_PF_TRISC_MOE_GEMM_MT).
[[gnu::noinline, maybe_unused]] static PfMoeGemmHandle start_local_moe_gemm_mt_head(
    uint32_t w_dram_base, uint32_t num_strips, uint32_t prefill_strips, uint32_t k_tiles, uint32_t wfmt,
    uint32_t m_rows, uint32_t rot, uint32_t act_mode, uint32_t x_l1_base, uint32_t out_l1_base,
    uint32_t row_scales_l1, uint32_t w_ring_base, uint32_t w_ring_stride, uint32_t ring_slots = 8u) {
    PfMoeGemmHandle h{};
    if (num_strips == 0u || m_rows == 0u) {
        return h;
    }
    if (g_trisc_mode != 4u) {
        ensure_trisc_mode(2u);
        g_trisc_mode = 4u;
    }
    const bool bf16_out = (act_mode == 1u || act_mode == 3u || act_mode == 4u);
    setup_moe_gemm_mt_cfg(wfmt, bf16_out);

    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t rg = (m_rows + 7u) >> 3;
    const uint32_t slots = (ring_slots >= 8u) ? ring_slots : 8u;
    const uint32_t ring_mask = slots - 1u;
    const uint32_t target = (prefill_strips < num_strips) ? prefill_strips : num_strips;

    volatile NcPfMoeGemmDesc &d = pf_moe_gemm_desc();
    const uint32_t seq = ++g_pf_op_seq;
    d.go = seq;
    d.num_strips = num_strips;
    d.k_tiles = k_tiles;
    d.wfmt = wfmt;
    d.m_rows = m_rows;
    d.rg = rg;
    d.act_mode = act_mode;
    d.out_mode = slots;
    d.x_l1_base = x_l1_base;
    d.out_l1_base = out_l1_base;
    d.out_s_stride = num_strips;
    d.scales_l1 = row_scales_l1;
    d.w_ring_base = w_ring_base;
    d.w_ring_stride = w_ring_stride;
    d.w_ready = 0u;
    d.w_free = 0u;
    d.sem_init_done = 0u;
    FENCE();

    h.s0 = trisc_issue(0u, NC_PF_TRISC_MOE_GEMM_MT);
    h.s1 = trisc_issue(1u, NC_PF_TRISC_MOE_GEMM_MT);
    h.s2 = trisc_issue(2u, NC_PF_TRISC_MOE_GEMM_MT);
    h.active = true;

    while (d.sem_init_done != seq) {
        FENCE();
    }
    volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + TT_MM_UNPACKED_GPR * 4u);

    const uint32_t vc = c.core_rank & 3u;
    uint32_t w_issued = 0u, w_landed = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    // Hard Law #1: <= 6 in-flight (<= 6 pkts < 8) when strip_b <= 16 KiB, <= 3 (<= 6 pkts) when > 16 KiB.
    const uint32_t max_w_inf = (strip_b > 16384u) ? 3u : 6u;
    uint32_t slot_rd_target[8]{};

    while (w_landed < target) {
        const uint32_t w_free_now = (*unpacked_gpr) & 0xFFFFu;
        while (w_issued < target && (w_issued - w_landed) < max_w_inf && (w_issued - w_free_now) < slots) {
            const uint32_t ch = (w_issued + rot) & 7u;
            const uint32_t ch_slot = w_issued >> 3;
            const uint32_t slot = w_issued & ring_mask;
            const uint32_t id = w_issued & 7u;
            noc0_read_chunked(c.dram_noc0[ch], w_dram_base + ch_slot * strip_b, w_ring_base + slot * w_ring_stride,
                              strip_b, id, vc, rd_issued);
            slot_rd_target[id] = rd_issued;
            ++w_issued;
        }
        while (w_landed < w_issued) {
            const uint32_t lid = w_landed & 7u;
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lid]) < 0 || !noc_id_idle(kNoc0, lid)) {
                break;
            }
            ++w_landed;
            d.w_ready = w_landed;
            FENCE();
        }
    }
    return h;
}

// Unified NOC0 pump: streams remaining MoE GEMM strips (IDs 0..7) AND next job's z_lat gather (IDs 8..11)
// concurrently while TRISC0/1/2 compute w2 and NCRISC transposes z_lat! Hard Law #1: <= 6 NOC0 pkts in flight.
[[gnu::noinline, maybe_unused]] static void pump_local_moe_gemm_mt_with_z(
    uint32_t w_dram_base, uint32_t num_strips, uint32_t start_strip, uint32_t k_tiles, uint32_t wfmt, uint32_t rot,
    uint32_t w_ring_base, uint32_t w_ring_stride, uint32_t ring_slots, bool has_nxt, uint32_t nxt_bs,
    const uint32_t *nxt_items, uint32_t z_lat_dram_base, uint32_t z_row_buf_l1, volatile NcPfNcriscMb &ncm) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t w_pkts = (strip_b + 16383u) >> 14;
    const uint32_t slots = (ring_slots >= 8u) ? ring_slots : 8u;
    const uint32_t ring_mask = slots - 1u;
    const uint32_t vc = c.core_rank & 3u;

    volatile NcPfMoeGemmDesc &d = pf_moe_gemm_desc();
    volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + TT_MM_UNPACKED_GPR * 4u);

    uint32_t w_issued = start_strip, w_landed = start_strip;
    uint32_t z_issued = 0u, z_done = 0u;
    const uint32_t z_total = has_nxt ? nxt_bs : 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t w_tgt[8]{};
    uint32_t z_tgt[4]{};

    while (w_landed < num_strips || z_done < z_total) {
        const uint32_t w_free_now = (*unpacked_gpr) & 0xFFFFu;
        const uint32_t w_buf = w_issued - w_free_now;
        uint32_t pkts_inf = (w_issued - w_landed) * w_pkts + (z_issued - z_done);

        // Interleave early z_lat rows once >= 8 w2 strips (2 full N-blocks) are buffered so NCRISC Z_TRANSPOSE
        // overlaps almost the entire w2 without ever starving TRISC0!
        if (z_issued < z_total && (w_issued == num_strips || w_buf >= 3u)) {
            const uint32_t z_cap = (w_issued == num_strips || w_buf >= 6u) ? 4u : 3u;
            while (z_issued < z_total && (z_issued - z_done) < z_cap && pkts_inf < 6u) {
                const uint32_t tok = nxt_items[z_issued * 2u] & 0xFFFFu;
                const uint32_t zl = z_issued & 3u;
                noc0_read_chunked(c.dram_noc0[tok & 7u], z_lat_dram_base + (tok >> 3) * 1536u,
                                  z_row_buf_l1 + z_issued * 1536u, 1536u, 8u + zl, vc, rd_issued);
                z_tgt[zl] = rd_issued;
                ++z_issued;
                ++pkts_inf;
            }
        }

        while (w_issued < num_strips && (w_issued - w_free_now) < slots && (pkts_inf + w_pkts) <= 6u) {
            const uint32_t ch = (w_issued + rot) & 7u;
            const uint32_t ch_slot = w_issued >> 3;
            const uint32_t slot = w_issued & ring_mask;
            const uint32_t id = w_issued & 7u;
            noc0_read_chunked(c.dram_noc0[ch], w_dram_base + ch_slot * strip_b, w_ring_base + slot * w_ring_stride,
                              strip_b, id, vc, rd_issued);
            w_tgt[id] = rd_issued;
            ++w_issued;
            pkts_inf += w_pkts;
        }

        while (w_landed < w_issued) {
            const uint32_t lid = w_landed & 7u;
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - w_tgt[lid]) < 0 || !noc_id_idle(kNoc0, lid)) {
                break;
            }
            ++w_landed;
            d.w_ready = w_landed;
            FENCE();
        }

        while (z_done < z_issued) {
            const uint32_t zl = z_done & 3u;
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - z_tgt[zl]) < 0 || !noc_id_idle(kNoc0, 8u + zl)) {
                break;
            }
            ++z_done;
            ncm.z_ready = z_done;
            FENCE();
        }
    }
}

[[gnu::noinline, maybe_unused]] static PfMoeGemmHandle start_local_moe_gemm_mt(
    uint32_t w_dram_base, uint32_t num_strips, uint32_t k_tiles, uint32_t wfmt, uint32_t m_rows, uint32_t rot,
    uint32_t act_mode, uint32_t x_l1_base, uint32_t out_l1_base, uint32_t row_scales_l1, uint32_t w_ring_base,
    uint32_t w_ring_stride, uint32_t ring_slots = 8u) {
    return start_local_moe_gemm_mt_head(w_dram_base, num_strips, num_strips, k_tiles, wfmt, m_rows, rot, act_mode,
                                        x_l1_base, out_l1_base, row_scales_l1, w_ring_base, w_ring_stride, ring_slots);
}

[[gnu::noinline, maybe_unused]] static void run_local_moe_gemm_mt(uint32_t w_dram_base, uint32_t num_strips,
                                                                  uint32_t k_tiles, uint32_t wfmt, uint32_t m_rows,
                                                                  uint32_t rot, uint32_t act_mode, uint32_t x_l1_base,
                                                                  uint32_t out_l1_base, uint32_t row_scales_l1,
                                                                  uint32_t w_ring_base, uint32_t w_ring_stride,
                                                                  uint32_t ring_slots = 8u) {
    const PfMoeGemmHandle h =
        start_local_moe_gemm_mt(w_dram_base, num_strips, k_tiles, wfmt, m_rows, rot, act_mode, x_l1_base, out_l1_base,
                                row_scales_l1, w_ring_base, w_ring_stride, ring_slots);
    finish_local_moe_gemm(h);
}

// Same high-reuse MoE GEMM when `num_strips <= 4` are ALREADY multicast in NC_PF_W_RING_ADDR (0 DRAM reads!).
[[gnu::noinline, maybe_unused]] static void run_local_moe_gemm_l1(uint32_t num_strips, uint32_t k_tiles, uint32_t wfmt,
                                                                  uint32_t m_rows, uint32_t x_l1_base,
                                                                  uint32_t out_l1_base, uint32_t out_s_stride) {
    if (num_strips == 0u || m_rows == 0u) {
        return;
    }
    if (g_trisc_mode != 4u) {
        ensure_trisc_mode(2u);
        g_trisc_mode = 4u;
    }
    setup_moe_gemm_cfg(wfmt, false);

    const uint32_t rg = (m_rows + 7u) >> 3;
    volatile NcPfMoeGemmDesc &d = pf_moe_gemm_desc();
    const uint32_t seq = ++g_pf_op_seq;
    d.go = seq;
    d.num_strips = num_strips;
    d.k_tiles = k_tiles;
    d.wfmt = wfmt;
    d.m_rows = m_rows;
    d.rg = rg;
    d.act_mode = 0u;
    d.out_mode = 0u;
    d.x_l1_base = x_l1_base;
    d.out_l1_base = out_l1_base;
    d.out_s_stride = out_s_stride;
    d.scales_l1 = 0u;
    d.w_ring_base = NC_PF_W_RING_ADDR;
    d.w_ring_stride = NC_DEC_W_RING_STRIDE;
    d.w_ready = num_strips;
    d.w_free = 0u;
    d.sem_init_done = 0u;
    FENCE();

    const uint32_t s0 = trisc_issue(0u, NC_PF_TRISC_MOE_GEMM);
    const uint32_t s1 = trisc_issue(1u, NC_PF_TRISC_MOE_GEMM);
    const uint32_t s2 = trisc_issue(2u, NC_PF_TRISC_MOE_GEMM);
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
    FENCE();
}

struct PfSpHandle {
    uint32_t s0 = 0u;
    uint32_t s1 = 0u;
    uint32_t s2 = 0u;
};

static inline PfSpHandle pf_launch_sp_op(uint32_t trisc_cmd) {
    if (g_trisc_mode != 3u) {
        ensure_trisc_mode(2u);
        g_trisc_mode = 3u;
    }
    volatile NcPfSpDesc &d = pf_sp_desc();
    d.sem_init_done = 0u;
    d.op = ++g_pf_op_seq;
    FENCE();
    PfSpHandle h{};
    h.s0 = trisc_issue(0u, trisc_cmd);
    h.s1 = trisc_issue(1u, trisc_cmd);
    h.s2 = trisc_issue(2u, trisc_cmd);
    return h;
}

static inline void pf_wait_sp_op(const PfSpHandle &h) {
    trisc_wait(0u, h.s0);
    trisc_wait(1u, h.s1);
    trisc_wait(2u, h.s2);
    FENCE();
}

static inline void pf_run_sp_op(uint32_t trisc_cmd) {
    pf_sp_desc().count = 1u;
    const PfSpHandle h = pf_launch_sp_op(trisc_cmd);
    pf_wait_sp_op(h);
}

} // namespace nc_pf
