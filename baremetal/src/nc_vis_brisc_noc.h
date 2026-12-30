// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Low-level NoC 0/1 (Hard Law #1 compliant), 120/100-core barrier, ERISC1 DRAM8 collectives,
// and 5-RISC worker boot/park/dispatch helpers for Stage 6 overlay_vision.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "mm_bench.h"
#include "nc_fw_common.h"
#include "nc_vis_ops.h"
#include "qb2_eth.h"

extern "C" [[gnu::optimize("Os")]] void *memset(void *dst, int v, size_t n) {
    auto *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; ++i) {
        p[i] = uint8_t(v);
    }
    return dst;
}

extern "C" [[gnu::optimize("Os")]] void *memcpy(void *dst, const void *src, size_t n) {
    auto *d = (uint8_t *)dst;
    const auto *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

namespace nc_vis {

constexpr uint32_t kNoc0 = 0xFFB20000u;
constexpr uint32_t kNoc1 = 0xFFB30000u;
constexpr uint32_t kNocOutIdBase = 0x240u;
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

static uint32_t g_sync_epoch = 0u;
static uint32_t g_eth_ready_epoch = 0u;
static uint32_t g_row_sync_epoch = 0u;
static uint32_t g_mm_seq = 0u;
static uint32_t g_vis_op_seq = 0u;
static uint64_t g_eth_cycles = 0u;
static uint32_t g_vis_prof[16] = {};
static bool g_trisc_ready = false;

static inline const volatile NcDecCfg &cfg_ro() {
    return *(const volatile NcDecCfg *)NC_DEC_CFG_ADDR;
}
static inline volatile NcDecCmd &cmd_rw() {
    return *(volatile NcDecCmd *)NC_DEC_CMD_ADDR;
}
static inline volatile NcVisCmd &vis_cmd_rw() {
    return *(volatile NcVisCmd *)NC_VIS_CMD_ADDR;
}
static inline const volatile NcVisCfg &vis_cfg_ro() {
    return *(const volatile NcVisCfg *)NC_VIS_CFG_ADDR;
}
static inline volatile NcVisTriscDesc &vis_desc() {
    return *(volatile NcVisTriscDesc *)NC_VIS_OP_ADDR;
}
static inline volatile NcVisNcriscMb &vis_nc_mb() {
    return *(volatile NcVisNcriscMb *)NC_VIS_NCRISC_MB_ADDR;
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

static inline void noc0_l1_write_async(uint32_t self_coord, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                       uint32_t bytes, uint32_t vc, uint32_t &wr0) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    while ((uint32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 6u) {
    }
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    ++wr0;
}

static inline void noc0_l1_drain(uint32_t wr0) {
    while ((int32_t)(PHYS_RD32(kNoc0WrAck) - wr0) < 0) {
    }
    FENCE();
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

static inline void noc1_write_chunked(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                      uint32_t vc, uint32_t &wr1, uint32_t id = 14u) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((uint32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 5u) {
        }
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        ++wr1;
        off += ch;
    }
}

static inline void noc1_drain(uint32_t wr1) {
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr1) < 0) {
    }
    FENCE();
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
            PHYS_WR32(base + NOC_PACKET_TAG, 15u << 10);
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

static inline void noc_mcast_setup(uint32_t noc, uint32_t cast_reserve) {
    const uint32_t base = noc + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = PHYS_RD32(noc + NOC_ID_LOGICAL) & 0xFFFu;
    noc_wait_cmd_all(noc);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_PACKET_TAG, 0u);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x80u | (4u << 13) | 0x20u | cast_reserve);
}

static inline void noc_mcast_chunked(uint32_t noc, uint32_t rect, uint32_t l1_addr, uint32_t bytes) {
    const uint32_t base = noc + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc_wait_cmd_all(noc);
        PHYS_WR32(base + NOC_TARG_ADDR_LO, l1_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_LO, l1_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_HI, rect);
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        off += ch;
    }
}

static inline void noc_mcast_src_dst(uint32_t noc, uint32_t rect, uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    const uint32_t base = noc + 3u * NOC_CMD_BUF_OFFSET;
    noc_wait_cmd_all(noc);
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_HI, rect);
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc_drain_all() {
    for (uint32_t id = 0u; id < 16u; ++id) {
        noc_wait_id(kNoc0, id);
        noc_wait_id(kNoc1, id);
    }
    FENCE();
}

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

// Non-blocking ERISC1 4-lane DRAM8 AllGather trigger (caller MUST ensure local DRAM writes are committed via sync_chip()).
// dst_stride == 0 defaults to ch_bytes; set dst_stride > ch_bytes to gather a sub-slice (e.g. head group) into full buffer!
// Returns the ERISC1 sequence number on rank 0 (0 on non-lead cores or single-chip).
[[gnu::noinline]] static uint32_t erisc_dram8_all_gather_start(uint32_t src_dram, uint32_t dst_base_dram,
                                                               uint32_t ch_bytes, uint32_t dst_stride = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u || c.core_rank != 0u) {
        return 0u;
    }
    volatile TtQb2EthTrigger *trig = (volatile TtQb2EthTrigger *)NC_DEC_ETH_TRIG_ADDR;
    uint32_t seq = trig->seq + 1u;
    if (seq == 0u || seq == TT_ETH_STOP) {
        seq = 1u;
    }
    trig->seq = seq;
    trig->q_bytes = ch_bytes << 1; // erisc_qb2.cpp: ch_bytes = q_bytes >> 1
    trig->src_coord = 0u;
    trig->src_addr = src_dram;
    trig->dst_coord = 0u;
    trig->dst_base = dst_base_dram;
    trig->dst_stride = (dst_stride != 0u) ? dst_stride : ch_bytes;
    trig->flags = TT_ETH_FLAG_STRIPED8 | 1u;
    FENCE();
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        noc1_write_sync(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 4u, NC_DEC_ETH_TRIG_ADDR + 4u, 28u, 0u);
    }
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        noc1_write_sync(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 0u, NC_DEC_ETH_TRIG_ADDR + 0u, 4u, 0u);
    }
    return seq;
}

[[gnu::noinline]] static void erisc_dram8_all_gather_wait(uint32_t eth_seq) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    if (c.core_rank == 0u) {
        const uint32_t t0 = wall_clock();
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            volatile uint32_t *done_p = (volatile uint32_t *)(NC_DEC_ETH_DONE_ADDR + lane * 16u);
            while (*done_p != eth_seq) {
                FENCE();
            }
        }
        FENCE();
        g_eth_cycles += (wall_clock() - t0);
    }
    sync_chip();
}

[[gnu::noinline]] static void erisc_dram8_all_gather(uint32_t src_dram, uint32_t dst_base_dram, uint32_t ch_bytes) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    sync_chip();
    const uint32_t eth_seq = erisc_dram8_all_gather_start(src_dram, dst_base_dram, ch_bytes);
    erisc_dram8_all_gather_wait(eth_seq);
}

static inline uint32_t trisc_issue(uint32_t idx, uint32_t cmd, uint32_t a0 = 0u, uint32_t a1 = 0u, uint32_t a2 = 0u,
                                   uint32_t a3 = 0u) {
    volatile TtMmTriscMailbox &box = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(idx);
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
    volatile TtMmTriscMailbox &box = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(idx);
    while (box.done != seq) {
        FENCE();
    }
}

static inline uint32_t vis_nc_issue(uint32_t op) {
    volatile NcVisNcriscMb &m = vis_nc_mb();
    m.op = op;
    FENCE();
    const uint32_t seq = m.go + 1u;
    m.go = seq;
    FENCE();
    return seq;
}

static inline void vis_nc_wait(uint32_t seq) {
    volatile NcVisNcriscMb &m = vis_nc_mb();
    while (m.done != seq) {
        FENCE();
    }
    FENCE();
}

static inline void vis_run_trisc_op(uint32_t cmd) {
    volatile NcVisTriscDesc &d = vis_desc();
    d.sem_init_done = 0u;
    d.out_ready = 0u;
    d.op = ++g_vis_op_seq;
    FENCE();
    const uint32_t s0 = trisc_issue(0u, cmd);
    const uint32_t s1 = trisc_issue(1u, cmd);
    const uint32_t s2 = trisc_issue(2u, cmd);
    trisc_wait(0u, s0);
    trisc_wait(1u, s1);
    trisc_wait(2u, s2);
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void boot_workers() {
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
    ten_cfg(2u, 0u);
    ten_cfg(13u, 0u);
    ten_cfg(15u, 0u);
    ten_cfg(18u, 1u);
    ten_cfg(20u, 0u);
    ten_cfg(24u, 0xFFFFu);
    ten_cfg(28u, 0x100u);
    ten_cfg(50u, 0x100u);
    ten_cfg(56u, 0x00100000u);
    ten_cfg(57u, 0u);
    ten_cfg(59u, 0x100u);
    ten_cfg(68u, 0u);
    ten_cfg(84u, 0x00400040u);
    ten_cfg(92u, 0u);
    ten_cfg(113u, 0x08u);
    ten_cfg(119u, 0u);
    ten_cfg(120u, uint32_t(DataFormat::BF16));
    ten_cfg(121u, 0x03u);
    ten_cfg(209u, 0u);
    ten_cfg(210u, 0u);
    ten_cfg(211u, 0u);

    auto *sp = (volatile uint32_t *)TT_MM_SYNC_ADDR;
    for (uint32_t i = 0u; i < sizeof(TtMmSync) / 4u; ++i) {
        sp[i] = 0u;
    }
    for (uint32_t t = 0u; t < 3u; ++t) {
        auto *mb_t = (volatile uint32_t *)TT_MM_TRISC_MAILBOX(t);
        for (uint32_t i = 0u; i < sizeof(TtMmTriscMailbox) / 4u; ++i) {
            mb_t[i] = 0u;
        }
    }
    auto *mb_nc = (volatile uint32_t *)NC_VIS_NCRISC_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(NcVisNcriscMb) / 4u; ++i) {
        mb_nc[i] = 0u;
    }
    auto *col_sync_p = (volatile uint32_t *)0x04F000u;
    for (uint32_t i = 0u; i < 384u; ++i) {
        col_sync_p[i] = 0u;
    }

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();
    PHYS_WR32(kNcriscPc, NC_DEC_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, TT_MM_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, TT_MM_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, TT_MM_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    ten_cfg(185u, 0x1Eu);
    FENCE();
    PHYS_WR32(kSoftReset, (sr0 | kSubResetBits) & ~kSubResetBits);
    FENCE();
    while (vis_nc_mb().done != NC_VIS_NCRISC_BOOT_MAGIC) {
        FENCE();
    }
    // Run one-time TT_MM_TRISC_SETUP on TRISC0..2 (all Vision ops share the exact same setup!)
    uint32_t s[3];
    for (uint32_t t = 0u; t < 3u; ++t) {
        s[t] = trisc_issue(t, TT_MM_TRISC_SETUP);
    }
    for (uint32_t t = 0u; t < 3u; ++t) {
        trisc_wait(t, s[t]);
    }
    g_trisc_ready = true;
}

[[gnu::noinline, gnu::optimize("Os")]] static void park_workers() {
    const uint32_t s_nc = vis_nc_issue(NC_VIS_NC_OP_STOP);
    uint32_t s[3];
    for (uint32_t t = 0u; t < 3u; ++t) {
        s[t] = trisc_issue(t, TT_MM_TRISC_PARK);
    }
    vis_nc_wait(s_nc);
    for (uint32_t t = 0u; t < 3u; ++t) {
        trisc_wait(t, s[t]);
    }
    PHYS_WR32(kSoftReset, PHYS_RD32(kSoftReset) | kSubResetBits);
    FENCE();
}

} // namespace nc_vis
