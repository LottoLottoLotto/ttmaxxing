// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Low-level NoC 0/1, 120-core barrier, ERISC1 collective, and 5-RISC lockstep MVMUL primitives
// for NemoChonk-Nano overlay_decode (Hard Law #1 compliant: NOC0 reads <= 6, NOC1 writes <= 3).
#pragma once

#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "nc_fw_common.h"
#include "qb2_eth.h"

namespace nc_dec {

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

// DRAM scratch offsets relative to cfg.scratch_dram_addr
constexpr uint32_t kScrBufA = 0x000000u;     // 2 MiB: general row-major BF16/FP32 matrix A (ch 0)
constexpr uint32_t kScrBufB = 0x200000u;     // 2 MiB: general row-major BF16/FP32 matrix B (ch 0)
constexpr uint32_t kScrXSc = 0x400000u;      // 1 MiB: pre-mixer x_shortcut [M, 3072] BF16 (ch 0)
constexpr uint32_t kScrDsaScore = 0x500000u; // 4 MiB: DSA indexer scores [n_avail] FP32 (ch 0)
constexpr uint32_t kScrDsaPart = 0x900000u;  // 2 MiB: 120 cores' partial FlashAttn (ch 0)
constexpr uint32_t kScrMoeWork = 0xB00000u;  // 4 MiB: MoE z_lat, routed_acc, h1, active expert list (ch 0)
constexpr uint32_t kScrTmpVec = 0xF00000u;   // 1 MiB: misc vectors (decay/beta/o_norm/final_h) (ch 0)

// 8-channel striped decode MoE scratch (relative to cfg.pf_scratch_dram_addr, 8 MiB/ch = 64 MiB total;
// mutually exclusive with overlay_prefill so zero extra GDDR6 footprint!)
constexpr uint32_t kDecScr8MoeH1 = 0x000000u;     // 80 KiB/ch: [320 routes, 1024] BF16 (route_idx & 7)
constexpr uint32_t kDecScr8MoeExpOut = 0x020000u; // 120 KiB/ch: [320 slots, 768] FP32 ((tok*10+k) & 7)
constexpr uint32_t kDecScr8GdpReplay = 0x600000u; // 1.5 MiB/ch (12 MiB total): 32L x 8U x 6H x 8 KiB SSM replay pkts

static uint32_t g_sync_epoch = 0u;
static uint32_t g_sync_arr_target = 0u;
static uint32_t g_worker_seq = 0u;
static uint32_t g_vec_op_seq = 0u;
static uint32_t g_eth_cycles = 0u;
static uint32_t g_mvmul_cfg_key = 0xFFFFFFFFu;
static uint32_t g_my_noc0 = 0u;
static uint32_t g_my_noc1 = 0u;
static uint32_t g_noc0_active = 0u;
static uint32_t g_noc1_active = 0u;

static inline void invalidate_mvmul_cfg() {
    g_mvmul_cfg_key = 0xFFFFFFFFu;
}

static inline const volatile NcDecCfg &cfg_ro() {
    return *(const volatile NcDecCfg *)NC_DEC_CFG_ADDR;
}

static inline volatile NcDecCmd &cmd_rw() {
    return *(volatile NcDecCmd *)NC_DEC_CMD_ADDR;
}

static inline const volatile NcLayerDesc &layer_desc(uint32_t bi) {
    return ((const volatile NcLayerDesc *)NC_DEC_LAYERS_ADDR)[bi];
}

static inline volatile NcDecMailbox &mb() {
    return *(volatile NcDecMailbox *)NC_DEC_MB_ADDR;
}

static inline volatile NcVecOpDesc &dec_vec_desc() {
    return *(volatile NcVecOpDesc *)NC_VEC_OP_ADDR;
}

[[gnu::noinline, gnu::optimize("Os")]] static uint32_t dec_launch_vec_op(uint32_t wcmd) {
    invalidate_mvmul_cfg();
    volatile NcVecOpDesc &d = dec_vec_desc();
    d.sem_init_done = 0u;
    d.op = ++g_vec_op_seq;
    FENCE();
    volatile NcDecMailbox &m = mb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = wcmd;
    FENCE();
    m.go = seq;
    FENCE();
    return seq;
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_wait_vec_op(uint32_t seq) {
    volatile NcDecMailbox &m = mb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_run_vec_op(uint32_t wcmd) {
    const uint32_t seq = dec_launch_vec_op(wcmd);
    dec_wait_vec_op(seq);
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

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_raw(uint32_t src_coord, uint32_t src_addr,
                                                                  uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                  uint32_t vc) {
    const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
    g_noc0_active |= (1u << id);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_sync(uint32_t src_coord, uint32_t src_addr,
                                                                   uint32_t dst_l1, uint32_t bytes) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        const uint32_t expected = PHYS_RD32(kNoc0RdResp) + 1u;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, c, 8u, 0u);
        while (PHYS_RD32(kNoc0RdResp) != expected) {
        }
        off += c;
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
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, c, id, vc);
        ++rd_issued;
        off += c;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_write_sync(uint32_t dst_coord, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc0_active |= (1u << 9u);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc0WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, c);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while (PHYS_RD32(kNoc0WrAck) != expected) {
        }
        off += c;
    }
}

// Non-posted static-VC async write on NOC1 (single <=16 KiB packet). Caller caps in-flight < 8 (Hard Law #1)!
[[gnu::noinline, gnu::optimize("Os")]] static void noc1_write_async(uint32_t dst_coord, uint32_t dst_addr,
                                                                     uint32_t src_l1, uint32_t bytes, uint32_t id,
                                                                     uint32_t vc = 0u) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    g_noc1_active |= (1u << id);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc1_write_sync(uint32_t dst_coord, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes, uint32_t vc = 0u) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc1_active |= (1u << 14u);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t c = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t expected = PHYS_RD32(kNoc1WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, c);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while (PHYS_RD32(kNoc1WrAck) != expected) {
        }
        off += c;
    }
}

// Posted VC4 multicast strictly inside a single non-wrapping rectangle `c.rects[ri]` (src excluded).
// Silicon Hard Law (INDEX.md:227, 291): MUST have at most ONE sender per rectangle! Because `c.rects[0..nr-1]`
// are physically X-disjoint column runs on Blackhole (separated by DRAM/ETH cols 8,9), K = num_rects leaders
// multicasting concurrently to their own `c.rects[ri]` are 100% deadlock-free!
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_mcast_rect(uint32_t ri, uint32_t dst_l1, uint32_t src_l1,
                                                                    uint32_t bytes, bool copy_self = false) {
    const volatile NcDecCfg &c = cfg_ro();
    if (copy_self && dst_l1 != src_l1) {
        noc0_write_sync(g_my_noc0, dst_l1, src_l1, bytes);
        FENCE();
    }
    const uint32_t x0 = c.rects[ri][0];
    const uint32_t y0 = c.rects[ri][1];
    const uint32_t x1 = c.rects[ri][2];
    const uint32_t y1 = c.rects[ri][3];
    if (x0 == x1 && y0 == y1) {
        return;
    }
    const uint32_t base = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    // Silicon Hard Law (INDEX.md:292): omit PATH_RESERVE (0x100) on silicon; keep for ttsim!
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);
    const uint32_t mcast_coord = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
    uint32_t posted = PHYS_RD32(kNoc0PostedSent);
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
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
    while (PHYS_RD32(kNoc0PostedSent) != posted) {
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_mcast_all(uint32_t dst_l1, uint32_t src_l1, uint32_t bytes,
                                                                   bool copy_self = true) {
    const volatile NcDecCfg &c = cfg_ro();
    if (copy_self && dst_l1 != src_l1) {
        noc0_write_sync(c.lead_coord, dst_l1, src_l1, bytes);
        FENCE();
    }
    if (c.num_cores <= 1u) {
        return;
    }
    const uint32_t nr = c.num_rects;
    for (uint32_t r = 0u; r < nr; ++r) {
        noc0_mcast_rect(r, dst_l1, src_l1, bytes, false);
    }
}

// Compute rank of top-left core (x0, y0) of each disjoint column-run rectangle `c.rects[0..nr-1]`,
// plus this core's rect index `my_ri` and whether this core is its rect's top-left leader.
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t dec_rect_leaders(uint32_t leader_rank[4], bool &is_leader) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t nr = c.num_rects;
    const uint32_t gc = c.grid_cols;
    const uint32_t my_x = c.col_x[c.grid_col];
    uint32_t my_ri = 0u;
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        const uint32_t x0 = c.rects[ri][0];
        const uint32_t x1 = c.rects[ri][2];
        uint32_t lr = 0u;
        for (uint32_t ci = 0u; ci < gc; ++ci) {
            if (c.col_x[ci] == x0) {
                lr = ci;
                break;
            }
        }
        leader_rank[ri] = lr;
        if (my_x >= x0 && my_x <= x1) {
            my_ri = ri;
        }
    }
    is_leader = (c.core_rank == leader_rank[my_ri]);
    return my_ri;
}

// Posted +1 atomic increment on NOC1 cmd_buf 3 (100% disjoint from NOC0 buf 2 sync_chip() and NCRISC NOC1 buf 2).
// Hard Law: `targ_l1` MUST be 16B-aligned in shared L1! Caller MUST drain prior NOC1 data writes before signaling!
[[gnu::noinline, gnu::optimize("Os")]] static void noc1_atomic_inc(uint32_t targ_coord, uint32_t targ_l1) {
    const uint32_t base = kNoc1 + 3u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, targ_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, targ_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, NC_DEC_SYNC_ARR_ADDR + 16u);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_PACKET_TAG, 0u);
    PHYS_WR32(base + NOC_CTRL, 0x01u | 0x80u | (1u << 13)); // posted atomic, static VC 1
    PHYS_WR32(base + NOC_AT_DATA, 1u);
    PHYS_WR32(base + NOC_AT_LEN_BE, 0x107Cu | ((targ_l1 >> 2) & 3u));
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

// Write [src_l1, bytes) to all `nr` disjoint rect leaders on NOC1 with hardware ack drain,
// and optionally signal each leader via posted +1 atomic increment at `inc_addr`.
[[gnu::noinline, gnu::optimize("Os")]] static void noc1_write_to_leaders(const uint32_t ldr[4], uint32_t nr,
                                                                         uint32_t dst_l1, uint32_t src_l1,
                                                                         uint32_t bytes, uint32_t vc,
                                                                         uint32_t inc_addr = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t t = PHYS_RD32(kNoc1WrAck) + nr;
    for (uint32_t i = 0u; i < nr; ++i) {
        noc1_write_async(c.all_coords[ldr[i]], dst_l1, src_l1, bytes, i, vc);
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - t) < 0) {
    }
    for (uint32_t i = 0u; i < nr; ++i) {
        while (!noc_id_idle(kNoc1, i)) {
        }
    }
    if (inc_addr != 0u) {
        for (uint32_t i = 0u; i < nr; ++i) {
            noc1_atomic_inc(c.all_coords[ldr[i]], inc_addr);
        }
    }
}

static inline void noc_drain_all() {
    uint32_t m0 = g_noc0_active;
    if (m0 != 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
               PHYS_RD32(kNoc0 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
        }
        while (m0 != 0u) {
            const uint32_t id = (uint32_t)__builtin_ctz(m0);
            noc_wait_id(kNoc0, id);
            m0 &= (m0 - 1u);
        }
        g_noc0_active = 0u;
    }
    uint32_t m1 = g_noc1_active;
    if (m1 != 0u) {
        while (PHYS_RD32(kNoc1 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
               PHYS_RD32(kNoc1 + 2u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) |
               PHYS_RD32(kNoc1 + 3u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL)) {
        }
        while (m1 != 0u) {
            const uint32_t id = (uint32_t)__builtin_ctz(m1);
            noc_wait_id(kNoc1, id);
            m1 &= (m1 - 1u);
        }
        g_noc1_active = 0u;
    }
    FENCE();
}

// Race-free O(1) 120-core barrier (Hard Law #1: strictly drains active NOC0/NOC1 ops first, then posted
// hardware atomic increment arrival at Lead Core 0 + 4 B static-VC4 multicast release!).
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
        g_sync_arr_target += (nc - 1u);
        volatile uint32_t *arr_cnt = (volatile uint32_t *)NC_DEC_SYNC_ARR_ADDR;
        while ((int32_t)(*arr_cnt - g_sync_arr_target) < 0) {
            FENCE();
        }
        *go_ptr = epoch;
        FENCE();
        noc0_mcast_all(NC_DEC_SYNC_GO_ADDR, NC_DEC_SYNC_GO_ADDR, 4u, false);
    } else {
        const uint32_t at = kNoc0 + 2u * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(at + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(at + NOC_CMD_CTRL, 1u);
        while ((int32_t)(*go_ptr - epoch) < 0) {
            FENCE();
        }
    }
    FENCE();
}

// One-way Lead -> All release barrier for Lead-Core-only phases (noc0_mcast_all / erisc_all_gather_lead) that
// IMMEDIATELY follow a full sync_chip(). Static VC4 on NOC0 is strictly FIFO ordered, so GO=epoch arrives after
// every preceding noc0_mcast_all chunk with ZERO 119-to-1 atomic arrival incast!
[[gnu::noinline]] static void mcast_release() {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t epoch = ++g_sync_epoch;
    if (nc <= 1u) {
        return;
    }
    volatile uint32_t *go_ptr = (volatile uint32_t *)NC_DEC_SYNC_GO_ADDR;
    if (rank == 0u) {
        noc_drain_all();
        *go_ptr = epoch;
        FENCE();
        noc0_mcast_all(NC_DEC_SYNC_GO_ADDR, NC_DEC_SYNC_GO_ADDR, 4u, false);
    } else {
        while ((int32_t)(*go_ptr - epoch) < 0) {
            FENCE();
        }
    }
    FENCE();
}

// Non-blocking ERISC1 L1 AllGather start (returns seq; caller MUST pair with erisc_all_gather_lead_wait(seq, t0)!).
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t erisc_all_gather_lead_src_start(uint32_t src_l1, uint32_t dst_base_l1,
                                                                  uint32_t dst_stride, uint32_t total_bytes,
                                                                  uint32_t &t0_out) {
    const volatile NcDecCfg &c = cfg_ro();
    t0_out = wall_clock();
    if (c.num_chips <= 1u) {
        return 0u;
    }
    volatile TtQb2EthTrigger *trig = (volatile TtQb2EthTrigger *)NC_DEC_ETH_TRIG_ADDR;
    const uint32_t seq = trig->seq + 1u;
    const uint32_t q_bytes = total_bytes >> 2;

    trig->seq = seq;
    trig->q_bytes = q_bytes;
    trig->src_coord = c.lead_noc1_coord;
    trig->src_addr = src_l1;
    trig->dst_coord = c.lead_noc1_coord;
    trig->dst_base = dst_base_l1;
    trig->dst_stride = dst_stride;
    trig->flags = 0u;
    FENCE();

    // 2-step ack on static VC 0: payload (+4..+31, 28 B across two 16B ETH L1 lines) MUST commit before
    // firing the 4B seq trigger (+0..+3), otherwise ERISC1 polling 0x67000 can read stale dst_stride/q_bytes!
    const uint32_t wr_t1 = PHYS_RD32(kNoc1WrAck) + 4u;
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        noc1_write_async(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 4u, NC_DEC_ETH_TRIG_ADDR + 4u, 28u, 10u + lane, 0u);
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t1) < 0 || !noc_id_idle(kNoc1, 10u) || !noc_id_idle(kNoc1, 11u) ||
           !noc_id_idle(kNoc1, 12u) || !noc_id_idle(kNoc1, 13u)) {
    }
    const uint32_t wr_t2 = PHYS_RD32(kNoc1WrAck) + 4u;
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        noc1_write_async(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 0u, NC_DEC_ETH_TRIG_ADDR + 0u, 4u, 10u + lane, 0u);
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t2) < 0 || !noc_id_idle(kNoc1, 10u) || !noc_id_idle(kNoc1, 11u) ||
           !noc_id_idle(kNoc1, 12u) || !noc_id_idle(kNoc1, 13u)) {
    }
    g_noc1_active &= ~(0xFu << 10u);
    return seq;
}

// 4-hub L1 AllGather using locked ERISC1's TT_ETH_FLAG_L1_QUAD mode:
//   - Quadrant q in [0..3] lives on hub_coords[q] at `src_l1` (`q_bytes` bytes, multiple of 64 B).
//   - Remote chips c != chip_rank land at hub_coords[q] `dst_base_l1 + c * dst_stride` (`q_bytes` bytes).
//   - ALL 4 ERISC1 lanes read/write 4 DISTINCT Tensix hubs simultaneously -> 1 collective for up to 192 KiB (M=32)!
[[gnu::noinline, gnu::optimize("Os"), maybe_unused]] static uint32_t
erisc_all_gather_quad_start(uint32_t src_l1, uint32_t dst_base_l1,
                                                              uint32_t dst_stride, uint32_t q_bytes,
                                                              const uint32_t hub_coords[4], uint32_t &t0_out) {
    const volatile NcDecCfg &c = cfg_ro();
    t0_out = wall_clock();
    if (c.num_chips <= 1u) {
        return 0u;
    }
    static_assert(NC_DEC_ETH_TRIG_ADDR + 4u * sizeof(TtQb2EthTrigger) <= NC_DEC_SYNC_ARR_ADDR,
                  "4 x TtQb2EthTrigger must fit NC_DEC_ETH_TRIG_ADDR..NC_DEC_SYNC_ARR_ADDR");
    volatile TtQb2EthTrigger *trigs = (volatile TtQb2EthTrigger *)NC_DEC_ETH_TRIG_ADDR;
    const uint32_t seq = trigs[0].seq + 1u;
    // Lane mapping (src=my_q_fwd, dst=my_q_other):
    //   lane 0 (CW0): q0 -> q1 | lane 1 (CW1): q2 -> q3 | lane 2 (CCW0): q1 -> q0 | lane 3 (CCW1): q3 -> q2
    const uint32_t s_q[4] = {0u, 2u, 1u, 3u};
    const uint32_t d_q[4] = {1u, 3u, 0u, 2u};
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        trigs[lane].seq = seq;
        trigs[lane].q_bytes = q_bytes;
        trigs[lane].src_coord = hub_coords[s_q[lane]];
        trigs[lane].src_addr = src_l1;
        trigs[lane].dst_coord = hub_coords[d_q[lane]];
        trigs[lane].dst_base = dst_base_l1;
        trigs[lane].dst_stride = dst_stride;
        trigs[lane].flags = TT_ETH_FLAG_L1_QUAD;
    }
    FENCE();
    const uint32_t wr_t1 = PHYS_RD32(kNoc1WrAck) + 4u;
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        const uint32_t t_addr = NC_DEC_ETH_TRIG_ADDR + lane * sizeof(TtQb2EthTrigger);
        noc1_write_async(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 4u, t_addr + 4u, 28u, 10u + lane, 0u);
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t1) < 0 || !noc_id_idle(kNoc1, 10u) || !noc_id_idle(kNoc1, 11u) ||
           !noc_id_idle(kNoc1, 12u) || !noc_id_idle(kNoc1, 13u)) {
    }
    const uint32_t wr_t2 = PHYS_RD32(kNoc1WrAck) + 4u;
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        const uint32_t t_addr = NC_DEC_ETH_TRIG_ADDR + lane * sizeof(TtQb2EthTrigger);
        noc1_write_async(c.eth_noc1[lane], TT_ETH_TRIGGER_ADDR + 0u, t_addr + 0u, 4u, 10u + lane, 0u);
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t2) < 0 || !noc_id_idle(kNoc1, 10u) || !noc_id_idle(kNoc1, 11u) ||
           !noc_id_idle(kNoc1, 12u) || !noc_id_idle(kNoc1, 13u)) {
    }
    g_noc1_active &= ~(0xFu << 10u);
    return seq;
}

[[gnu::noinline]] static void erisc_all_gather_lead_wait(uint32_t seq, uint32_t t0, bool wait_only = false) {
    if (seq == 0u) {
        return;
    }
    if (wait_only) {
        t0 = wall_clock();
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

// Lead-core ERISC1 L1 AllGather with explicit source L1 address (total_bytes MUST be a multiple of 256).
// ERISC1 reads local chip's data from `src_l1` and writes ONLY remote chips into `dst_base_l1 + c * dst_stride`
// (`c != chip_rank`), never touching `dst_base_l1 + chip_rank * dst_stride`.
[[gnu::noinline, gnu::optimize("Os")]] static void erisc_all_gather_lead_src(uint32_t src_l1, uint32_t dst_base_l1, uint32_t dst_stride,
                                                        uint32_t total_bytes) {
    uint32_t t0 = 0u;
    const uint32_t seq = erisc_all_gather_lead_src_start(src_l1, dst_base_l1, dst_stride, total_bytes, t0);
    erisc_all_gather_lead_wait(seq, t0);
}

// Lead-core ERISC1 L1 AllGather: total_bytes MUST be a multiple of 256 (q_bytes = total_bytes / 4 multiple of 64).
// Chip chip_rank's input MUST ALREADY be placed at dst_base_l1 + chip_rank * dst_stride on Lead Core 0!
// On return, dst_base_l1 + c * dst_stride holds chip c's data for all c in [0..3].
static inline void erisc_all_gather_lead(uint32_t dst_base_l1, uint32_t dst_stride, uint32_t total_bytes) {
    erisc_all_gather_lead_src(dst_base_l1 + cfg_ro().chip_rank * dst_stride, dst_base_l1, dst_stride, total_bytes);
}

// Lead-core in-place BF16 AllReduce of `[m_rows, dim]` at `buf_l1` (uses NC_DEC_Y_L1_ADDR as 4-chip 48KB staging).
// buf_l1 MUST NOT overlap NC_DEC_Y_L1_ADDR when m_rows > 8.
[[gnu::noinline, gnu::optimize("Os")]] static void erisc_all_reduce_bf16_lead(uint16_t *buf, uint32_t count, uint32_t stage_l1) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    // Stage holds 4 chips x up to 48 KiB (= 24,576 BF16 elements = 8 rows x 3072) inside 192 KiB Y_L1!
    constexpr uint32_t kMaxChunkElems = 24576u; // 49,152 B (multiple of 256 B)
    uint32_t off = 0u;
    while (off < count) {
        const uint32_t rem = count - off;
        const uint32_t n = (rem > kMaxChunkElems) ? kMaxChunkElems : rem;
        const uint32_t bytes_raw = n * 2u;
        const uint32_t bytes_pad = (bytes_raw + 255u) & ~255u;
        const uint32_t my_slot_addr = stage_l1 + c.chip_rank * bytes_pad;
        noc0_write_sync(c.lead_coord, my_slot_addr, (uint32_t)(uintptr_t)(buf + off), bytes_raw);
        auto *my_slot = (uint16_t *)my_slot_addr;
        for (uint32_t i = bytes_raw; i < bytes_pad; i += 2u) {
            my_slot[i >> 1] = 0u;
        }
        FENCE();
        erisc_all_gather_lead(stage_l1, bytes_pad, bytes_pad);
        if ((n & 63u) == 0u && (((uintptr_t)(buf + off)) & 15u) == 0u) {
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 0u;
            vd.n_rows = n >> 4;
            vd.src0_l1 = stage_l1 + 0u * bytes_pad;
            vd.src1_l1 = stage_l1 + 1u * bytes_pad;
            vd.src2_l1 = stage_l1 + 2u * bytes_pad;
            vd.src3_l1 = stage_l1 + 3u * bytes_pad;
            vd.out0_l1 = (uint32_t)(uintptr_t)(buf + off);
            dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
        } else {
            const auto *p0 = (const uint16_t *)(stage_l1 + 0u * bytes_pad);
            const auto *p1 = (const uint16_t *)(stage_l1 + 1u * bytes_pad);
            const auto *p2 = (const uint16_t *)(stage_l1 + 2u * bytes_pad);
            const auto *p3 = (const uint16_t *)(stage_l1 + 3u * bytes_pad);
            for (uint32_t i = 0u; i < n; ++i) {
                const float s = nc_math::bf16_to_f32(p0[i]) + nc_math::bf16_to_f32(p1[i]) +
                                nc_math::bf16_to_f32(p2[i]) + nc_math::bf16_to_f32(p3[i]);
                buf[off + i] = nc_math::f32_to_bf16(s);
            }
        }
        off += n;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void erisc_all_reduce_f32_lead(float *buf, uint32_t count, uint32_t stage_l1) {
    const volatile NcDecCfg &c = cfg_ro();
    if (c.num_chips <= 1u) {
        return;
    }
    constexpr uint32_t kMaxChunkElems = 12288u; // 49,152 B
    uint32_t off = 0u;
    while (off < count) {
        const uint32_t rem = count - off;
        const uint32_t n = (rem > kMaxChunkElems) ? kMaxChunkElems : rem;
        const uint32_t bytes_raw = n * 4u;
        const uint32_t bytes_pad = (bytes_raw + 255u) & ~255u;
        const uint32_t my_slot_addr = stage_l1 + c.chip_rank * bytes_pad;
        noc0_write_sync(c.lead_coord, my_slot_addr, (uint32_t)(uintptr_t)(buf + off), bytes_raw);
        auto *my_slot = (float *)my_slot_addr;
        for (uint32_t i = bytes_raw; i < bytes_pad; i += 4u) {
            my_slot[i >> 2] = 0.0f;
        }
        FENCE();
        erisc_all_gather_lead(stage_l1, bytes_pad, bytes_pad);
        if ((n & 63u) == 0u && (((uintptr_t)(buf + off)) & 15u) == 0u) {
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 1u;
            vd.n_rows = n >> 4;
            vd.src0_l1 = stage_l1 + 0u * bytes_pad;
            vd.src1_l1 = stage_l1 + 1u * bytes_pad;
            vd.src2_l1 = stage_l1 + 2u * bytes_pad;
            vd.src3_l1 = stage_l1 + 3u * bytes_pad;
            vd.out0_l1 = (uint32_t)(uintptr_t)(buf + off);
            dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
        } else {
            const auto *p0 = (const float *)(stage_l1 + 0u * bytes_pad);
            const auto *p1 = (const float *)(stage_l1 + 1u * bytes_pad);
            const auto *p2 = (const float *)(stage_l1 + 2u * bytes_pad);
            const auto *p3 = (const float *)(stage_l1 + 3u * bytes_pad);
            for (uint32_t i = 0u; i < n; ++i) {
                buf[off + i] = p0[i] + p1[i] + p2[i] + p3[i];
            }
        }
        off += n;
    }
}

// Collective multi-core BF16 AllReduce (all cores call; result lands in `buf` on Core 0).
// Splits SFPU_AR_SUM across 8 cores (<= 192 Dst rows/core = 1 Dst pass!) when count > 6144!
[[gnu::noinline, gnu::optimize("Os")]] static void erisc_all_reduce_bf16_chip(uint16_t *buf, uint32_t count,
                                                                              uint32_t stage_l1) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    if (c.num_chips <= 1u) {
        sync_chip();
        return;
    }
    if (count <= 6144u || nc < 8u || (((uintptr_t)buf) & 15u) != 0u) {
        if (rank == 0u) {
            erisc_all_reduce_bf16_lead(buf, count, stage_l1);
        }
        sync_chip();
        return;
    }
    constexpr uint32_t kMaxChunkElems = 24576u; // 48 KiB/chip = 1,536 Dst rows -> 192 rows/core across 8 cores!
    uint32_t off = 0u;
    while (off < count) {
        const uint32_t rem = count - off;
        const uint32_t n = (rem > kMaxChunkElems) ? kMaxChunkElems : rem;
        const uint32_t bytes_raw = n * 2u;
        const uint32_t bytes_pad = (bytes_raw + 255u) & ~255u;
        if (rank == 0u) {
            const uint32_t my_slot_addr = stage_l1 + c.chip_rank * bytes_pad;
            noc0_write_sync(c.lead_coord, my_slot_addr, (uint32_t)(uintptr_t)(buf + off), bytes_raw);
            auto *my_slot = (uint16_t *)my_slot_addr;
            for (uint32_t i = bytes_raw; i < bytes_pad; i += 2u) {
                my_slot[i >> 1] = 0u;
            }
            FENCE();
            erisc_all_gather_lead(stage_l1, bytes_pad, bytes_pad);
        }
        sync_chip();

        const uint32_t n_rows = n >> 4;
        const uint32_t w_cores = ((n & 511u) == 0u && n_rows >= 32u) ? 8u : 1u;
        if (rank < w_cores) {
            const uint32_t rows_per = n_rows / w_cores;
            const uint32_t slice_b = rows_per * 32u; // <= 6,144 B
            const uint32_t slice_off = rank * slice_b;
            const uint32_t dst_lead = (uint32_t)(uintptr_t)(buf + off) + slice_off;
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 0u;
            vd.n_rows = rows_per;
            if (rank == 0u) {
                vd.src0_l1 = stage_l1 + 0u * bytes_pad;
                vd.src1_l1 = stage_l1 + 1u * bytes_pad;
                vd.src2_l1 = stage_l1 + 2u * bytes_pad;
                vd.src3_l1 = stage_l1 + 3u * bytes_pad;
                vd.out0_l1 = dst_lead;
                dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
            } else {
                const uint32_t loc_in = NC_DEC_SCRATCH_ADDR;           // 4 x 8 KiB = 32 KiB
                const uint32_t loc_out = NC_DEC_SCRATCH_ADDR + 0x8000u; // 8 KiB
                const uint32_t vc = rank & 3u;
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    noc0_read_chunked(c.lead_coord, stage_l1 + chp * bytes_pad + slice_off, loc_in + chp * 0x2000u,
                                      slice_b, chp, vc, rd_t);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0) {}
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    while (!noc_id_idle(kNoc0, chp)) {}
                }
                FENCE();
                vd.src0_l1 = loc_in + 0x0000u;
                vd.src1_l1 = loc_in + 0x2000u;
                vd.src2_l1 = loc_in + 0x4000u;
                vd.src3_l1 = loc_in + 0x6000u;
                vd.out0_l1 = loc_out;
                dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
                noc1_write_sync(c.lead_noc1_coord, dst_lead, loc_out, slice_b, vc);
            }
        }
        sync_chip();
        off += n;
    }
}

// Collective multi-core FP32 AllReduce (all cores call; result lands in `buf` on Core 0).
[[gnu::noinline, gnu::optimize("Os")]] static void erisc_all_reduce_f32_chip(float *buf, uint32_t count,
                                                                             uint32_t stage_l1) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    if (c.num_chips <= 1u) {
        sync_chip();
        return;
    }
    if (count <= 3072u || nc < 8u || (((uintptr_t)buf) & 15u) != 0u) {
        if (rank == 0u) {
            erisc_all_reduce_f32_lead(buf, count, stage_l1);
        }
        sync_chip();
        return;
    }
    constexpr uint32_t kMaxChunkElems = 12288u; // 48 KiB/chip = 768 Dst rows -> 96 rows/core across 8 cores!
    uint32_t off = 0u;
    while (off < count) {
        const uint32_t rem = count - off;
        const uint32_t n = (rem > kMaxChunkElems) ? kMaxChunkElems : rem;
        const uint32_t bytes_raw = n * 4u;
        const uint32_t bytes_pad = (bytes_raw + 255u) & ~255u;
        if (rank == 0u) {
            const uint32_t my_slot_addr = stage_l1 + c.chip_rank * bytes_pad;
            noc0_write_sync(c.lead_coord, my_slot_addr, (uint32_t)(uintptr_t)(buf + off), bytes_raw);
            auto *my_slot = (float *)my_slot_addr;
            for (uint32_t i = bytes_raw; i < bytes_pad; i += 4u) {
                my_slot[i >> 2] = 0.0f;
            }
            FENCE();
            erisc_all_gather_lead(stage_l1, bytes_pad, bytes_pad);
        }
        sync_chip();

        const uint32_t n_rows = n >> 4;
        const uint32_t w_cores = ((n & 511u) == 0u && n_rows >= 32u) ? 8u : 1u;
        if (rank < w_cores) {
            const uint32_t rows_per = n_rows / w_cores;
            const uint32_t slice_b = rows_per * 64u; // <= 6,144 B
            const uint32_t slice_off = rank * slice_b;
            const uint32_t dst_lead = (uint32_t)(uintptr_t)(buf + off) + slice_off;
            volatile NcVecOpDesc &vd = dec_vec_desc();
            vd.mode = 1u;
            vd.n_rows = rows_per;
            if (rank == 0u) {
                vd.src0_l1 = stage_l1 + 0u * bytes_pad;
                vd.src1_l1 = stage_l1 + 1u * bytes_pad;
                vd.src2_l1 = stage_l1 + 2u * bytes_pad;
                vd.src3_l1 = stage_l1 + 3u * bytes_pad;
                vd.out0_l1 = dst_lead;
                dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
            } else {
                const uint32_t loc_in = NC_DEC_SCRATCH_ADDR;
                const uint32_t loc_out = NC_DEC_SCRATCH_ADDR + 0x8000u;
                const uint32_t vc = rank & 3u;
                uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    noc0_read_chunked(c.lead_coord, stage_l1 + chp * bytes_pad + slice_off, loc_in + chp * 0x2000u,
                                      slice_b, chp, vc, rd_t);
                }
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0) {}
                for (uint32_t chp = 0u; chp < 4u; ++chp) {
                    while (!noc_id_idle(kNoc0, chp)) {}
                }
                FENCE();
                vd.src0_l1 = loc_in + 0x0000u;
                vd.src1_l1 = loc_in + 0x2000u;
                vd.src2_l1 = loc_in + 0x4000u;
                vd.src3_l1 = loc_in + 0x6000u;
                vd.out0_l1 = loc_out;
                dec_run_vec_op(NC_WCMD_SFPU_AR_SUM);
                noc1_write_sync(c.lead_noc1_coord, dst_lead, loc_out, slice_b, vc);
            }
        }
        sync_chip();
        off += n;
    }
}

// ============================================================================
// 5-RISC Worker Boot & Lockstep MVMUL Engine
// ============================================================================
[[gnu::noinline, gnu::optimize("Os")]] static void boot_workers() {
    // Hard Law #1 / NIU_CFG_0 bit 16 invariant: NOC0=1, NOC1=0, plus packet tag tracking enabled!
    PHYS_WR32(kNoc0 + 0x100u, PHYS_RD32(kNoc0 + 0x100u) | (1u << 16));
    PHYS_WR32(kNoc1 + 0x100u, PHYS_RD32(kNoc1 + 0x100u) & ~(1u << 16));
    PHYS_WR32(kNoc0 + 0x060u, 0xFFFFu);
    PHYS_WR32(kNoc1 + 0x060u, 0xFFFFu);
    g_my_noc0 = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    g_my_noc1 = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
    g_noc0_active = 0u;
    g_noc1_active = 0u;
    g_sync_arr_target = 0u;

    // Pre-program NOC0 ATOMIC cmd_buf 2 for O(1) posted atomic arrival increment at Lead Core 0!
    // (NC_DEC_SYNC_ARR_ADDR was zeroed by dec_bundle.zeros[1] before BRISC release.)
    const volatile NcDecCfg &c = cfg_ro();
    {
        const uint32_t at = kNoc0 + 2u * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(at + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(at + NOC_TARG_ADDR_LO, NC_DEC_SYNC_ARR_ADDR);
        PHYS_WR32(at + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(at + NOC_TARG_ADDR_HI, c.lead_coord);
        PHYS_WR32(at + NOC_RET_ADDR_LO, NC_DEC_SYNC_ARR_ADDR + 16u);
        PHYS_WR32(at + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(at + NOC_RET_ADDR_HI, g_my_noc0);
        PHYS_WR32(at + NOC_PACKET_TAG, 0u);
        PHYS_WR32(at + NOC_CTRL, 0x01u | 0x80u | (1u << 13)); // posted atomic, static VC 1
        PHYS_WR32(at + NOC_AT_DATA, 1u);
        PHYS_WR32(at + NOC_AT_LEN_BE, 0x107Cu | ((NC_DEC_SYNC_ARR_ADDR >> 2) & 3u));
    }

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
    ten_cfg(57u, 0u);
    ten_cfg(119u, 0u);
    ten_cfg(209u, 0u);
    ten_cfg(210u, 0u);
    ten_cfg(211u, 0u);
    ten_cfg(28u, 0x00000100u);
    ten_cfg(50u, 0x00000100u);
    ten_cfg(56u, 0x00100000u);
    ten_cfg(59u, 0x00000100u);
    ten_cfg(68u, 0x00000000u);
    ten_cfg(84u, 0x00400040u);
    ten_cfg(92u, 0x00000000u);
    ten_cfg(113u, 0x00000008u);

    auto *mb_w = (volatile uint32_t *)NC_DEC_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(NcDecMailbox) / 4u; ++i) {
        mb_w[i] = 0u;
    }

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();
    invalidate_mvmul_cfg();

    PHYS_WR32(kNcriscPc, NC_DEC2_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, NC_DEC2_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, NC_DEC2_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, NC_DEC2_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    ten_cfg(185u, 0xEu);
    FENCE();

    PHYS_WR32(kSoftReset, sr0 & ~kSubResetBits);
    FENCE();

    volatile NcDecMailbox &m = mb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.heartbeat[r] == 0u) {
            FENCE();
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void park_workers() {
    volatile NcDecMailbox &m = mb();
    m.cmd = NC_WCMD_STOP;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();
}

static inline void setup_mvmul_cfg(uint32_t wfmt, uint32_t m_rows) {
    const uint32_t key = (wfmt << 1) | ((m_rows == 1u) ? 1u : 0u);
    if (g_mvmul_cfg_key == key) {
        return;
    }
    g_mvmul_cfg_key = key;
    const uint32_t wdf = (wfmt == NC_WFMT_BFP4) ? uint32_t(DataFormat::BFP4) : uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    ten_cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wdf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, 0x00000001u); // FP32 output pack
    ten_cfg(71u, 0u);
    ten_cfg(72u, wdf | (1u << 8)); // transpose = 1 for BFP8/BFP4
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    ten_cfg(112u, (((m_rows == 1u) ? 64u : 512u) << 16) | 0x10u | bf16);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
}

// Tile row-major BF16 `[m_rows, K]` into `NC_DEC_X_ACT_ADDR` for 5-RISC MVMUL.
// Row-group g (0..rg-1) starts at `g * k_tiles * 256 B` (`row1` compact: `k_tiles * 32 B`).
static inline void tile_x_to_l1(const uint16_t *src_rm, uint32_t m_rows, uint32_t K) {
    const uint32_t k_tiles = K >> 4;
    auto *dst = (uint16_t *)NC_DEC_X_ACT_ADDR;
    if (m_rows == 1u) {
        const auto *s32 = (const uint32_t *)src_rm;
        auto *d32 = (uint32_t *)dst;
        for (uint32_t i = 0u; i < (K >> 1); ++i) {
            d32[i] = s32[i];
        }
        FENCE();
        return;
    }
    const uint32_t rg = (m_rows + 7u) >> 3;
    const uint32_t grp_u16 = k_tiles * 128u; // k_tiles * 8 * 16
    for (uint32_t g = 0u; g < rg; ++g) {
        uint16_t *gd = dst + g * grp_u16;
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            const uint32_t k0 = kt << 4;
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t mr = g * 8u + r;
                auto *row_d = (uint32_t *)(gd + (kt * 8u + r) * 16u);
                if (mr < m_rows) {
                    const auto *sr = (const uint32_t *)(src_rm + mr * K + k0);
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
    }
    FENCE();
}

// Output consumer mode for run_mvmul_strips:
enum class OutSink : uint32_t {
    LeadL1Bf16 = 0u,        // Write BF16 row-major [m_rows, N_out] to Lead Core `dst_addr` (via NOC1)
    LeadL1F32 = 1u,         // Write FP32 row-major [m_rows, N_out] to Lead Core `dst_addr` (via NOC1)
    LeadL1Bf16Relu2 = 2u,   // Apply clamped_relu2 then write BF16 row-major to Lead Core `dst_addr`
    DramCh0Bf16 = 3u,       // Write BF16 row-major [m_rows, N_out] to DRAM ch0 `dst_addr` (via NOC1)
    DramCh0Bf16Relu2 = 4u,  // Apply clamped_relu2 then write BF16 row-major to DRAM ch0 `dst_addr`
    DramStripedF32 = 5u,    // NCRISC writes raw FP32 [rg*8, 16] strips directly to 8-ch striped DRAM (LM head!)
    LocalL1AccumF32 = 6u,   // Accumulate w_scale[m] * out[m, 0..15] directly into local L1 FP32 buffer
    DramStripedF32Top64 = 7u, // NCRISC writes DRAM striped FP32 + fused local Top-64 in SCRATCH_L1
    Top64OnlyF32 = 8u,        // NCRISC computes fused local Top-64 in SCRATCH_L1 only (no DRAM logit write)
    LeadL1Bf16StripMajor = 9u,// Write BF16 strip-major [n_strips, m_rows, 16] to Lead Core `dst_addr` (1 contiguous NOC1 write!)
    GdpOwnerL1 = 10u,         // NCRISC writes BF16 [m_rows, 16] strips directly to Conv (rank 1..66) / Gate (rank 67..72) L1!
    LeadL1XActRelu2 = 11u,    // Apply clamped_relu2 then write directly in X_ACT tiled layout [rg][kt][8][16] to Lead Core!
    QuadHubBf16 = 12u,        // Write BF16 row-major directly to 4 quadrant hubs (q_slot + loc_r*6144 + col0*2) for L1_QUAD!
    RectLeadersXActRelu2 = 13u, // Write X_ACT tiled clamped_relu2 directly to all c.num_rects disjoint rect leaders!
};

// Isolated 1-cycle LDM-stack producer-consumer loop for split Top-64 (BRISC owns rows [mr_mid .. m_rows-1], <= 4 rows).
// Kept noinline so non-LMH callers of run_mvmul_strips (e.g. run_dsa_mixer_ex) pay ZERO stack overhead!
// Cross-ERISC W_RING slot-0 prefetch state (core-local, self-verifying tag; only non-Lead cores prefetch!)
static uint32_t g_wring_pref_base = 0u;
static uint32_t g_wring_pref_tag = 0u; // strip_id (for strip0) or (0x80000000u | (global_s << 16) | kt0) for ksplit
static uint32_t g_wring_pref_bytes = 0u;

struct NcWringPrefDesc {
    uint32_t w_dram_base;
    uint32_t n_strips;     // 0 = disabled; 0xFFFFFFFFu = ks=3 moe_gate+down
    uint32_t k_tiles;
    uint32_t wfmt;
    uint32_t rot;
    uint32_t aux_dram_base; // for ks=3: ld.moe_down_addr
    uint32_t aux_wfmt;      // for ks=3: wf_down
    bool remap_sh1;         // true for row32 MoE shared_w1 (remap rect leaders' strips -> idle cores 97..98)
};

// Remap MoE shared_w1 strips off rect leaders (0, 6 on 120c; 0, 5 on 100c) onto idle cores 97..97+nr-1
// so leaders mcast pre-routed z_lat + rh 100% overlapped with shared_w1!
[[gnu::noinline, gnu::optimize("Os")]] static uint32_t dec_sh1_remap_strip(uint32_t rank, uint32_t nc) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t nr = c.num_rects;
    if (nc < 97u + nr || nr == 0u || nr > 2u) {
        return 0xFFFFFFFFu;
    }
    uint32_t ldr[4];
    bool is_ldr = false;
    dec_rect_leaders(ldr, is_ldr);
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        if (ldr[ri] >= 64u) {
            return 0xFFFFFFFFu;
        }
    }
    if (is_ldr) {
        return 0xFFFFFFFEu;
    }
    if (rank >= 97u && rank < 97u + nr) {
        return ldr[rank - 97u];
    }
    return 0xFFFFFFFFu;
}

struct NcWringAsyncState {
    uint32_t rd_t = 0u;
    uint32_t base = 0u;
    uint32_t tag = 0u;
    uint32_t bytes = 0u;
    bool active = false;
};

static inline bool dec_wring_skip(const NcWringPrefDesc &pf, uint32_t rank, uint32_t nc) {
    return (pf.n_strips == 288u) && (rank == 0u || (nc == 120u && rank >= 67u && rank <= 72u));
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_prefetch_wring_slot0_start(const NcWringPrefDesc &pf,
                                                                                  NcWringAsyncState &st,
                                                                                  bool skip_288 = true) {
    st.active = false;
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t ovr = (pf.remap_sh1 && pf.n_strips == 64u) ? dec_sh1_remap_strip(rank, nc) : 0xFFFFFFFFu;
    const uint32_t s_rank = (ovr != 0xFFFFFFFFu) ? ovr : rank;
    if (pf.n_strips == 0u || pf.n_strips == 0xFFFFFFFFu || s_rank >= pf.n_strips ||
        (skip_288 && dec_wring_skip(pf, s_rank, nc))) {
        return;
    }
    const uint32_t vc = rank & 3u;
    const uint32_t tile_b = (pf.wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = pf.k_tiles * tile_b;
    const uint32_t ch = (s_rank + pf.rot) & 7u;
    const uint32_t ch_slot = s_rank >> 3;
    uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(c.dram_noc0[ch], pf.w_dram_base + ch_slot * strip_b, NC_DEC2_W_RING_ADDR, strip_b, 4u, vc, rd_t);
    st.rd_t = rd_t;
    st.base = pf.w_dram_base;
    st.tag = s_rank;
    st.bytes = strip_b;
    st.active = true;
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_prefetch_wring_slot0_wait(NcWringAsyncState &st) {
    if (!st.active) {
        return;
    }
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - st.rd_t) < 0 || !noc_id_idle(kNoc0, 4u)) {
    }
    FENCE();
    g_wring_pref_base = st.base;
    g_wring_pref_tag = st.tag;
    g_wring_pref_bytes = st.bytes;
    st.active = false;
}

[[gnu::noinline, gnu::optimize("Os")]] static void dec_prefetch_wring_slot0(const NcWringPrefDesc &pf) {
    if (pf.n_strips != 0xFFFFFFFFu) {
        NcWringAsyncState st;
        dec_prefetch_wring_slot0_start(pf, st, /*skip_288=*/false);
        dec_prefetch_wring_slot0_wait(st);
        return;
    }
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    if (true) {
        // ks=3 moe_gate + moe_down on rank [nc-60..nc-1] (disjoint from Core 0 on 100c & 120c!)
        if (nc < 92u) {
            return;
        }
        const uint32_t moe_base_rank = nc - 60u;
        if (rank < moe_base_rank || rank >= moe_base_rank + 60u) {
            return;
        }
        const uint32_t loc = rank - moe_base_rank;
        uint32_t s_idx = 0u, kp = loc;
        while (kp >= 3u) {
            kp -= 3u;
            ++s_idx;
        }
        const uint32_t kt0 = kp << 6;
        const bool is_down = (s_idx >= 8u);
        const uint32_t global_s = is_down ? (s_idx - 8u) : s_idx;
        const uint32_t w_addr = is_down ? pf.aux_dram_base : pf.w_dram_base;
        const uint32_t wfmt = is_down ? pf.aux_wfmt : pf.wfmt;
        const uint32_t dat_b = (wfmt == NC_WFMT_BFP4) ? 128u : 256u;
        const uint32_t tile_b = dat_b + 16u;
        const uint32_t k_tiles_full = NC_DIM >> 4;
        const uint32_t k_tiles = 64u;
        const uint32_t full_strip_b = k_tiles_full * tile_b;
        const uint32_t chunk0 = kt0 & ~127u;
        const uint32_t loc_t = kt0 - chunk0;
        const uint32_t rem_full = k_tiles_full - chunk0;
        const uint32_t ct_full = (rem_full < 128u) ? rem_full : 128u;
        const uint32_t ch = global_s & 7u;
        const uint32_t ch_slot = global_s >> 3;
        const uint32_t chunk_dram = w_addr + ch_slot * full_strip_b + chunk0 * tile_b;
        const uint32_t exp_b = k_tiles * 16u;
        const uint32_t payload_b = k_tiles * dat_b;
        uint32_t rd_t = PHYS_RD32(kNoc0RdResp);
        noc0_read_chunked(c.dram_noc0[ch], chunk_dram + loc_t * 16u, NC_DEC2_W_RING_ADDR, exp_b, 0u, vc, rd_t);
        noc0_read_chunked(c.dram_noc0[ch], chunk_dram + ct_full * 16u + loc_t * dat_b, NC_DEC2_W_RING_ADDR + exp_b,
                          payload_b, 1u, vc, rd_t);
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_t) < 0 || !noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u)) {
        }
        FENCE();
        g_wring_pref_base = w_addr;
        g_wring_pref_tag = 0x80000000u | (global_s << 16) | kt0;
        g_wring_pref_bytes = exp_b + payload_b;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_mvmul_strips_split_top64_ldm(uint32_t w_dram_base, uint32_t my_strips,
                                                               uint32_t strip_b, uint32_t rot, uint32_t mr_mid,
                                                               uint32_t br_rows, uint32_t chip_vocab_base,
                                                               uint32_t gmask_row_bits) {
    const volatile NcDecCfg &c = cfg_ro();
    volatile NcDecMailbox &m = mb();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t vc = rank & 3u;
    const uint32_t w_slots = (strip_b > 28672u) ? 2u : 4u;
    const uint32_t w_mask = w_slots - 1u;
    const uint32_t w_stride = (strip_b > 28672u) ? 0x00D000u : 0x007000u;
    const uint32_t max_w_inf = w_slots;

    uint32_t ldm_ord[4][64];
    uint32_t ldm_idx[4][64];
    uint32_t w_issued = 0u;
    uint32_t w_landed = 0u;
    uint32_t brisc_t64_done = 0u;
    uint32_t out_freed = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t slot_rd_target[4]{};

    auto sync_split_out_free = [&]() {
        const uint32_t nc_d = m.top64_nc_done;
        const uint32_t can_free = (brisc_t64_done < nc_d) ? brisc_t64_done : nc_d;
        if (can_free > out_freed) {
            out_freed = can_free;
            m.out_free = out_freed;
            FENCE();
        }
    };

    while (w_landed < my_strips || brisc_t64_done < my_strips) {
        while (w_issued < my_strips && (w_issued - w_landed) < max_w_inf && (w_issued - m.w_free) < w_slots) {
            const uint32_t global_s = rank + w_issued * nc;
            const uint32_t ch = (global_s + rot) & 7u;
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
        if (brisc_t64_done < my_strips && m.out_ready > brisc_t64_done) {
            const uint32_t slot = brisc_t64_done & (NC_DEC2_OUT_RING_SLOTS - 1u);
            const uint32_t global_s = rank + brisc_t64_done * nc;
            const auto *sp = (const uint32_t *)(NC_DEC2_OUT_RING_ADDR + slot * NC_DEC2_OUT_RING_STRIDE);
            const uint32_t v0 = chip_vocab_base + (global_s << 4);
            if (brisc_t64_done < 4u) {
                const uint32_t base_i = brisc_t64_done << 4;
                for (uint32_t r = 0u; r < br_rows; ++r) {
                    const uint32_t mr = mr_mid + r;
                    const uint32_t *row_p = sp + mr * 16u;
                    uint32_t *h_ord = ldm_ord[r];
                    uint32_t *h_idx = ldm_idx[r];
                    const uint16_t m16 = (((gmask_row_bits >> mr) & 1u) != 0u)
                                             ? ((const uint16_t *)(NC_DEC_Y_L1_ADDR + mr * 8192u))[global_s]
                                             : 0xFFFFu;
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint32_t bits = (((m16 >> i) & 1u) != 0u) ? row_p[i] : 0xFF800000u;
                        h_ord[base_i + i] = nc_math::f32_bits_to_ord(bits);
                        h_idx[base_i + i] = v0 + i;
                    }
                    if (brisc_t64_done == 3u) {
                        nc_math::top64_heapify_64(h_ord, h_idx);
                    }
                }
            } else {
                for (uint32_t r = 0u; r < br_rows; ++r) {
                    const uint32_t mr = mr_mid + r;
                    const uint16_t m16 = (((gmask_row_bits >> mr) & 1u) != 0u)
                                             ? ((const uint16_t *)(NC_DEC_Y_L1_ADDR + mr * 8192u))[global_s]
                                             : 0xFFFFu;
                    nc_math::top64_scan16_masked(ldm_ord[r], ldm_idx[r], sp + mr * 16u, v0, m16);
                }
            }
            ++brisc_t64_done;
        }
        sync_split_out_free();
    }

    // Flush BRISC's rows [mr_mid .. m_rows-1] ONCE from 1-cycle LDM to L1 heap_base before NC_WCMD_SORT_TOP64!
    auto *heap_base = (uint32_t *)NC_DEC_SCRATCH_ADDR;
    for (uint32_t r = 0u; r < br_rows; ++r) {
        uint32_t *dst_o = heap_base + (mr_mid + r) * 128u;
        uint32_t *dst_i = dst_o + 64u;
        const uint32_t *src_o = ldm_ord[r];
        const uint32_t *src_i = ldm_idx[r];
        for (uint32_t i = 0u; i < 64u; i += 4u) {
            dst_o[i + 0u] = src_o[i + 0u];
            dst_o[i + 1u] = src_o[i + 1u];
            dst_o[i + 2u] = src_o[i + 2u];
            dst_o[i + 3u] = src_o[i + 3u];
            dst_i[i + 0u] = src_i[i + 0u];
            dst_i[i + 1u] = src_i[i + 1u];
            dst_i[i + 2u] = src_i[i + 2u];
            dst_i[i + 3u] = src_i[i + 3u];
        }
    }
    FENCE();
}

// Execute 5-RISC lockstep MVMUL for matrix `W[n_strips*16, k_tiles*16]` distributed round-robin across `num_cores`.
// X_ACT_L1 MUST ALREADY BE TILED on all cores!
[[gnu::noinline, gnu::optimize("Os")]] static void run_mvmul_strips(uint32_t w_dram_base, uint32_t n_strips, uint32_t k_tiles, uint32_t wfmt,
                                               uint32_t m_rows, uint32_t rot, OutSink sink, uint32_t dst_addr,
                                               uint32_t dst_row_elems, uint32_t col_offset = 0u,
                                               const float *row_scales = nullptr, uint32_t dram_stage_l1 = 0u,
                                               uint32_t strip_rank_ovr = 0xFFFFFFFFu, uint32_t gmask_row_bits = 0u) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t s_rank = (strip_rank_ovr != 0xFFFFFFFFu) ? strip_rank_ovr : rank;
    const bool dram_via_l1 = (sink == OutSink::DramCh0Bf16 || sink == OutSink::DramCh0Bf16Relu2);
    const uint32_t dram_total_b = m_rows * dst_row_elems * 2u;
    const uint32_t l1_stage_addr =
        (dram_stage_l1 != 0u) ? dram_stage_l1 : ((dram_total_b <= 86016u) ? NC_DEC_Y_L1_ADDR : NC_DEC_SCRATCH_ADDR);
    const uint32_t my_strips = (s_rank < n_strips) ? (((n_strips - 1u - s_rank) / nc) + 1u) : 0u;
    if (my_strips == 0u) {
        g_wring_pref_base = 0u;
        if (dram_via_l1) {
            sync_chip();
            sync_chip();
        }
        return;
    }

    const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);
    const uint32_t x_grp_b = k_tiles * 256u;
    const bool ncrisc_dram = (sink == OutSink::DramStripedF32 || sink == OutSink::DramStripedF32Top64 ||
                              sink == OutSink::Top64OnlyF32 || sink == OutSink::GdpOwnerL1);
    const bool split_top64 = (sink == OutSink::Top64OnlyF32 && m_rows > 1u);
    const uint32_t ncrisc_om = (sink == OutSink::DramStripedF32)
                                   ? 1u
                                   : ((sink == OutSink::DramStripedF32Top64)
                                          ? 2u
                                          : (split_top64
                                                 ? 4u
                                                 : ((sink == OutSink::Top64OnlyF32)
                                                        ? 3u
                                                        : ((sink == OutSink::GdpOwnerL1) ? 5u : 0u))));
    const bool do_relu2 = (sink == OutSink::LeadL1Bf16Relu2 || sink == OutSink::DramCh0Bf16Relu2 ||
                           sink == OutSink::LeadL1XActRelu2 || sink == OutSink::RectLeadersXActRelu2);
    const bool do_bf16 = (sink == OutSink::LeadL1Bf16 || sink == OutSink::DramCh0Bf16 ||
                          sink == OutSink::GdpOwnerL1 || sink == OutSink::QuadHubBf16);
    const uint32_t act_mode = do_relu2 ? 1u : (do_bf16 ? 3u : 0u);
    const uint32_t chip_vocab_base = c.chip_rank * (c.lm_head_strips_chip << 4);
    const uint32_t mr_mid = m_rows >> 1;
    auto *heap_base = (uint32_t *)NC_DEC_SCRATCH_ADDR;
    if (split_top64 && my_strips < 4u) {
        for (uint32_t mr = mr_mid; mr < m_rows; ++mr) {
            uint32_t *h_ord = heap_base + mr * 128u;
            uint32_t *h_idx = h_ord + 64u;
            for (uint32_t i = 0u; i < 64u; ++i) {
                h_ord[i] = 0u;
                h_idx[i] = 0xFFFFFFFFu;
            }
        }
    }

    setup_mvmul_cfg(wfmt, m_rows);

    volatile NcDecMailbox &m = mb();
    m.cmd = NC_WCMD_MVMUL;
    m.num_strips = my_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.m_rows = m_rows;
    m.row_groups = rg;
    m.x_grp_bytes = x_grp_b;
    m.out_mode = ncrisc_om;
    m.act_mode = act_mode;
    m.chip_vocab_base = chip_vocab_base;
    m.top64_nc_done = 0u;
    m.gmask_row_bits = gmask_row_bits;
    m.dst_dram_base = dst_addr;
    m.dst_dram_stride = (m_rows == 1u) ? 64u : (rg * 512u);
    m.strip_id_base = s_rank;
    m.num_cores = nc;
    m.core_rank = rank;
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        m.dram_noc1[ch] = c.dram_noc1[ch];
    }
    m.vc = rank & 3u;
    const bool split_t64_ldm = split_top64 && ((m_rows - mr_mid) <= 4u) && (my_strips >= 4u);
    const bool pref_hit =
        (!split_t64_ldm && g_wring_pref_base == w_dram_base && g_wring_pref_tag == s_rank && g_wring_pref_bytes == strip_b);
    g_wring_pref_base = 0u;

    m.rot = rot;
    m.w_ready = pref_hit ? 1u : 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    FENCE();

    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    if (ncrisc_om == 1u || ncrisc_om == 2u || ncrisc_om == 5u) {
        g_noc1_active |= (0xFu << 10u);
    }

    const uint32_t vc = rank & 3u;
    uint32_t w_issued = pref_hit ? 1u : 0u;
    uint32_t w_landed = pref_hit ? 1u : 0u;
    uint32_t out_done = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    // Hard Law #1: noc0_read_chunked caps in-flight chunks strictly < 6 (< 8); 2x52K (>28K) or 4x28K (<=28K) in 112 KiB.
    const uint32_t w_slots = nc_dec2_w_ring_slots(k_tiles, wfmt);
    const uint32_t w_mask = w_slots - 1u;
    const uint32_t w_stride = nc_dec2_w_ring_stride(k_tiles, wfmt);
    const uint32_t max_w_inf = w_slots;

    auto drain_one_out = [&]() {
        const uint32_t slot = out_done & (NC_DEC2_OUT_RING_SLOTS - 1u);
        const uint32_t out_base = NC_DEC2_OUT_RING_ADDR + slot * NC_DEC2_OUT_RING_STRIDE;
        const auto *out_f = (const float *)out_base;
        const uint32_t global_s = s_rank + out_done * nc;
        const uint32_t col0 = col_offset + (global_s << 4);

        if (sink == OutSink::LeadL1XActRelu2 || sink == OutSink::RectLeadersXActRelu2) {
            // TRISC1/TRISC2 ALREADY packed clamped_relu2 BF16 as [rg][8 rows][16 BF16] (256 B/group) in OUT_RING!
            // Write directly into X_ACT tiled layout [g][kt][8][16] on Lead Core (or all c.num_rects disjoint leaders)!
            uint32_t lr_dst[4] = {0u, 0u, 0u, 0u};
            uint32_t nr_dst = 1u;
            if (sink == OutSink::RectLeadersXActRelu2) {
                bool dummy_ldr = false;
                dec_rect_leaders(lr_dst, dummy_ldr);
                nr_dst = c.num_rects;
            }
            if (m_rows == 1u) {
                const uint32_t off = col0 * 2u;
                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                uint32_t n_wr = 0u;
                for (uint32_t i = 0u; i < nr_dst; ++i) {
                    const uint32_t ri = (nr_dst > 1u) ? ((i + rank) % nr_dst) : 0u;
                    const uint32_t ldr = lr_dst[ri];
                    if (rank == ldr) {
                        const auto *s32 = (const uint32_t *)out_base;
                        auto *d32 = (uint32_t *)(dst_addr + off);
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            d32[k] = s32[k];
                        }
                    } else {
                        noc1_write_async(c.all_coords[ldr], dst_addr + off, out_base, 32u, n_wr & 3u, vc);
                        ++wr_issued;
                        ++n_wr;
                    }
                }
                if (n_wr > 0u) {
                    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                    }
                    const uint32_t n_id = (n_wr < 4u) ? n_wr : 4u;
                    for (uint32_t id = 0u; id < n_id; ++id) {
                        while (!noc_id_idle(kNoc1, id)) {
                        }
                    }
                }
            } else {
                const uint32_t rem = m_rows & 7u;
                if (rem != 0u) {
                    auto *z32 = (uint32_t *)(out_base + (rg - 1u) * 256u + rem * 32u);
                    const uint32_t zw = (8u - rem) * 8u;
                    for (uint32_t k = 0u; k < zw; ++k) {
                        z32[k] = 0u;
                    }
                    FENCE();
                }
                const uint32_t grp_b = dst_row_elems * 16u; // (dst_row_elems / 16) * 256 B
                const uint32_t kt_off = (col0 >> 4) * 256u;
                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                uint32_t n_wr = 0u;
                for (uint32_t i = 0u; i < nr_dst; ++i) {
                    const uint32_t ri = (nr_dst > 1u) ? ((i + rank) % nr_dst) : 0u;
                    const uint32_t ldr = lr_dst[ri];
                    if (rank == ldr) {
                        for (uint32_t g = 0u; g < rg; ++g) {
                            const auto *s32 = (const uint32_t *)(out_base + g * 256u);
                            auto *d32 = (uint32_t *)(dst_addr + g * grp_b + kt_off);
                            for (uint32_t k = 0u; k < 64u; ++k) {
                                d32[k] = s32[k];
                            }
                        }
                    } else {
                        const uint32_t dst_c = c.all_coords[ldr];
                        for (uint32_t g = 0u; g < rg; ++g) {
                            while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 6u) {
                            }
                            if (n_wr >= 8u) {
                                while (!noc_id_idle(kNoc1, n_wr & 7u)) {
                                }
                            }
                            noc1_write_async(dst_c, dst_addr + g * grp_b + kt_off, out_base + g * 256u, 256u,
                                             n_wr & 7u, vc);
                            ++wr_issued;
                            ++n_wr;
                        }
                    }
                }
                if (n_wr > 0u) {
                    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                    }
                    const uint32_t n_id = (n_wr < 8u) ? n_wr : 8u;
                    for (uint32_t id = 0u; id < n_id; ++id) {
                        while (!noc_id_idle(kNoc1, id)) {
                        }
                    }
                }
            }
        } else if (sink == OutSink::QuadHubBf16) {
            // Direct 4-hub BF16 scatter for L1_QUAD ERISC1 AG: 4x NOC1 write BW + zero hub pull in ww Step 0!
            const uint32_t q_rows = (m_rows + 3u) >> 2;
            const uint32_t q_bytes = q_rows * dst_row_elems * 2u;
            const uint32_t q_slot = dst_addr + c.chip_rank * q_bytes;
            uint32_t mr = rank;
            while (mr >= m_rows) {
                mr -= m_rows;
            }
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            uint32_t n_wr = 0u;
            for (uint32_t mi = 0u; mi < m_rows; ++mi) {
                uint32_t mq = 0u;
                uint32_t lr = mr;
                while (lr >= q_rows) {
                    lr -= q_rows;
                    ++mq;
                }
                const uint32_t hub_r = mq * q_rows;
                const uint32_t dst_a = q_slot + (lr * dst_row_elems + col0) * 2u;
                const uint32_t src_a = out_base + mr * 32u;
                if (hub_r == rank) {
                    const auto *s32 = (const uint32_t *)src_a;
                    auto *d32 = (uint32_t *)dst_a;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        d32[k] = s32[k];
                    }
                } else {
                    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 6u) {
                    }
                    if (n_wr >= 8u) {
                        while (!noc_id_idle(kNoc1, n_wr & 7u)) {
                        }
                    }
                    noc1_write_async(c.all_coords[hub_r], dst_a, src_a, 32u, n_wr & 7u, vc);
                    ++wr_issued;
                    ++n_wr;
                }
                if (++mr == m_rows) {
                    mr = 0u;
                }
            }
            if (n_wr > 0u) {
                while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                }
                const uint32_t n_id = (n_wr < 8u) ? n_wr : 8u;
                for (uint32_t id = 0u; id < n_id; ++id) {
                    while (!noc_id_idle(kNoc1, id)) {
                    }
                }
            }
        } else if (do_relu2 || do_bf16) {
            // TRISC1/TRISC2 ALREADY applied SFPU clamped_relu2 / RNE BF16 and packed 32 B/row into OUT_RING!
            const uint32_t l1_base = dram_via_l1 ? l1_stage_addr : dst_addr;
            if (rank == 0u) {
                for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                    const auto *s32 = (const uint32_t *)(out_base + mr * 32u);
                    auto *d32 = (uint32_t *)(l1_base + (mr * dst_row_elems + col0) * 2u);
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        d32[k] = s32[k];
                    }
                }
            } else if (m_rows == 1u) {
                noc1_write_sync(c.lead_noc1_coord, l1_base + col0 * 2u, out_base, 32u, vc);
            } else {
                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
                    }
                    const uint32_t src_addr = out_base + mr * 32u;
                    const uint32_t byte_off = (mr * dst_row_elems + col0) * 2u;
                    noc1_write_async(c.lead_noc1_coord, l1_base + byte_off, src_addr, 32u, mr & 3u, vc);
                    ++wr_issued;
                }
                while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                }
            }
        } else if (sink == OutSink::LeadL1F32) {
            if (rank == 0u) {
                for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                    const auto *s32 = (const uint32_t *)(out_base + mr * 64u);
                    auto *d32 = (uint32_t *)(dst_addr + (mr * dst_row_elems + col0) * 4u);
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        d32[k] = s32[k];
                    }
                }
            } else if (m_rows == 1u) {
                noc1_write_sync(c.lead_noc1_coord, dst_addr + col0 * 4u, out_base, 64u, vc);
            } else {
                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
                    }
                    const uint32_t src_addr = out_base + mr * 64u;
                    const uint32_t byte_off = (mr * dst_row_elems + col0) * 4u;
                    noc1_write_async(c.lead_noc1_coord, dst_addr + byte_off, src_addr, 64u, mr & 3u, vc);
                    ++wr_issued;
                }
                while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
                }
            }
        } else if (sink == OutSink::LocalL1AccumF32) {
            auto *acc = (float *)dst_addr;
            for (uint32_t mr = 0u; mr < m_rows; ++mr) {
                const float *src_r = out_f + mr * 16u;
                const float sc = row_scales ? row_scales[mr] : 1.0f;
                float *dst_r = acc + mr * dst_row_elems + col0;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dst_r[k] += sc * src_r[k];
                }
            }
        }
        ++out_done;
        m.out_free = out_done;
        FENCE();
    };

    // Dual-RISC split Top-64 (out_mode == 4): NCRISC scans rows [0..mr_mid-1], BRISC scans rows [mr_mid..m_rows-1]
    // interleaved 1 strip at a time with NOC0 weight prefetches so DRAM reads stay 100% saturated and OUT_RING never stalls!
    uint32_t brisc_t64_done = 0u;
    uint32_t out_freed = 0u;
    auto drain_brisc_top64 = [&]() {
        const uint32_t slot = brisc_t64_done & (NC_DEC2_OUT_RING_SLOTS - 1u);
        const uint32_t global_s = rank + brisc_t64_done * nc;
        const auto *sp = (const uint32_t *)(NC_DEC2_OUT_RING_ADDR + slot * NC_DEC2_OUT_RING_STRIDE);
        const uint32_t v0 = chip_vocab_base + (global_s << 4);
        if (brisc_t64_done < 4u && my_strips >= 4u) {
            const uint32_t base_i = brisc_t64_done << 4;
            for (uint32_t mr = mr_mid; mr < m_rows; ++mr) {
                const uint32_t *row_p = sp + mr * 16u;
                uint32_t *h_ord = heap_base + mr * 128u;
                uint32_t *h_idx = h_ord + 64u;
                const uint16_t m16 = (((gmask_row_bits >> mr) & 1u) != 0u)
                                         ? ((const uint16_t *)(NC_DEC_Y_L1_ADDR + mr * 8192u))[global_s]
                                         : 0xFFFFu;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint32_t bits = (((m16 >> i) & 1u) != 0u) ? row_p[i] : 0xFF800000u;
                    h_ord[base_i + i] = nc_math::f32_bits_to_ord(bits);
                    h_idx[base_i + i] = v0 + i;
                }
                if (brisc_t64_done == 3u) {
                    nc_math::top64_heapify_64(h_ord, h_idx);
                }
            }
        } else {
            for (uint32_t mr = mr_mid; mr < m_rows; ++mr) {
                uint32_t *h_ord = heap_base + mr * 128u;
                const uint16_t m16 = (((gmask_row_bits >> mr) & 1u) != 0u)
                                         ? ((const uint16_t *)(NC_DEC_Y_L1_ADDR + mr * 8192u))[global_s]
                                         : 0xFFFFu;
                nc_math::top64_scan16_masked(h_ord, h_ord + 64u, sp + mr * 16u, v0, m16);
            }
        }
        ++brisc_t64_done;
    };
    auto sync_split_out_free = [&]() {
        const uint32_t nc_d = m.top64_nc_done;
        const uint32_t can_free = (brisc_t64_done < nc_d) ? brisc_t64_done : nc_d;
        if (can_free > out_freed) {
            out_freed = can_free;
            m.out_free = out_freed;
            FENCE();
        }
    };

    // Unified deadlock-free producer-consumer loop!
    if (split_t64_ldm) {
        run_mvmul_strips_split_top64_ldm(w_dram_base, my_strips, strip_b, rot, mr_mid, m_rows - mr_mid,
                                         chip_vocab_base, gmask_row_bits);
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) {
                FENCE();
            }
        }
    } else {
        uint32_t slot_rd_target[4]{};
        while (w_landed < my_strips || (!ncrisc_dram && out_done < my_strips) ||
               (split_top64 && brisc_t64_done < my_strips)) {
            while (w_issued < my_strips && (w_issued - w_landed) < max_w_inf && (w_issued - m.w_free) < w_slots) {
                const uint32_t global_s = s_rank + w_issued * nc;
                const uint32_t ch = (global_s + rot) & 7u;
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
            if (!ncrisc_dram) {
                while (out_done < my_strips && m.out_ready > out_done) {
                    drain_one_out();
                }
            } else if (split_top64) {
                if (brisc_t64_done < my_strips && m.out_ready > brisc_t64_done) {
                    drain_brisc_top64();
                }
                sync_split_out_free();
            }
        }

        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) {
                if (split_top64 && out_freed < my_strips) {
                    sync_split_out_free();
                }
                FENCE();
            }
        }
    }
    if ((sink == OutSink::Top64OnlyF32 || sink == OutSink::DramStripedF32Top64) && m_rows > 1u) {
        // 5-RISC parallel 1-cycle LDM-stack Quicksort of per-core Top-64 rows (~3 us total for B=8!)
        const uint32_t sseq = ++g_worker_seq;
        m.cmd = NC_WCMD_SORT_TOP64;
        m.m_rows = m_rows;
        FENCE();
        m.go = sseq;
        FENCE();
        auto *hb = (uint32_t *)NC_DEC_SCRATCH_ADDR;
        for (uint32_t mr = 4u; mr < m_rows; mr += 5u) {
            uint32_t *so = hb + mr * 128u;
            nc_math::top64_sort_row_ldm(so, so + 64u);
        }
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != sseq) {
                FENCE();
            }
        }
        FENCE();
    }
    if (dram_via_l1) {
        sync_chip();
        if (rank == 0u) {
            noc1_write_sync(c.dram_noc1[0], dst_addr, l1_stage_addr, (dram_total_b + 63u) & ~63u, 0u);
        }
        sync_chip();
    }
}

using LocalMvmulStripCb = void (*)(void *ctx, uint32_t out_done, uint32_t global_s, const void *out_ptr);

// Local barrier-free single-core 5-RISC lockstep MVMUL over contiguous strips `[strip_first .. strip_first+my_strips)`
// with fused TRISC1 SFPU act_mode (0=FP32, 1=clamped_relu2->BF16, 2=row_scale->FP32, 3=RNE BF16).
// NC_DEC_X_ACT_ADDR MUST ALREADY BE TILED locally on this core!
[[gnu::noinline, gnu::optimize("Os")]] static void run_local_dec_mvmul_impl(uint32_t w_dram_base, uint32_t strip_first, uint32_t my_strips,
                                                       uint32_t k_tiles, uint32_t wfmt, uint32_t m_rows, uint32_t rot,
                                                       uint32_t act_mode, const float *row_scales,
                                                       LocalMvmulStripCb on_strip, void *ctx,
                                                       uint32_t dram_strip_stride = 0u) {
    if (my_strips == 0u) {
        return;
    }
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const uint32_t strip_b = k_tiles * tile_b;
    const uint32_t eff_stride = (dram_strip_stride != 0u) ? dram_strip_stride : strip_b;
    const uint32_t rg = (m_rows == 1u) ? 1u : ((m_rows + 7u) >> 3);
    const uint32_t x_grp_b = k_tiles * 256u;

    setup_mvmul_cfg(wfmt, m_rows);

    volatile NcDecMailbox &m = mb();
    m.cmd = NC_WCMD_MVMUL;
    m.num_strips = my_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.m_rows = m_rows;
    m.row_groups = rg;
    m.x_grp_bytes = x_grp_b;
    m.out_mode = 0u;
    m.act_mode = act_mode;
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

    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();

    g_wring_pref_base = 0u;
    const uint32_t vc = rank & 3u;
    uint32_t w_issued = 0u, w_landed = 0u, out_done = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    const uint32_t w_slots = nc_dec2_w_ring_slots(k_tiles, wfmt);
    const uint32_t w_mask = w_slots - 1u;
    const uint32_t w_stride = nc_dec2_w_ring_stride(k_tiles, wfmt);
    const uint32_t max_w_inf = w_slots;
    uint32_t slot_rd_target[4]{};

    while (w_landed < my_strips || out_done < my_strips) {
        while (w_issued < my_strips && (w_issued - w_landed) < max_w_inf && (w_issued - m.w_free) < w_slots) {
            const uint32_t global_s = strip_first + w_issued;
            const uint32_t ch = (global_s + rot) & 7u;
            const uint32_t ch_slot = global_s >> 3;
            const uint32_t slot = w_issued & w_mask;
            noc0_read_chunked(c.dram_noc0[ch], w_dram_base + ch_slot * eff_stride, NC_DEC2_W_RING_ADDR + slot * w_stride,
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
        while (out_done < my_strips && m.out_ready > out_done) {
            const uint32_t oslot = out_done & (NC_DEC2_OUT_RING_SLOTS - 1u);
            const auto *out_ptr = (const void *)(NC_DEC2_OUT_RING_ADDR + oslot * NC_DEC2_OUT_RING_STRIDE);
            on_strip(ctx, out_done, strip_first + out_done, out_ptr);
            ++out_done;
            m.out_free = out_done;
            FENCE();
        }
    }

    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
}

template <typename OnStripFn>
static inline void run_local_dec_mvmul(uint32_t w_dram_base, uint32_t strip_first, uint32_t my_strips, uint32_t k_tiles,
                                       uint32_t wfmt, uint32_t m_rows, uint32_t rot, uint32_t act_mode,
                                       const float *row_scales, OnStripFn &&on_strip, uint32_t dram_strip_stride = 0u) {
    auto thunk = [](void *ctx, uint32_t od, uint32_t gs, const void *op) {
        (*(OnStripFn *)ctx)(od, gs, op);
    };
    run_local_dec_mvmul_impl(w_dram_base, strip_first, my_strips, k_tiles, wfmt, m_rows, rot, act_mode, row_scales,
                             thunk, (void *)&on_strip, dram_strip_stride);
}

static uint32_t g_dsa_op_seq = 0u;

static inline volatile NcTensixOpDesc &dsa_op_desc() {
    return *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
}

static inline uint32_t dec_launch_dsa_op(uint32_t wcmd, uint32_t init_w_ready = 0u) {
    invalidate_mvmul_cfg();
    volatile NcTensixOpDesc &d = dsa_op_desc();
    d.sem_init_done = 0u;
    d.pack_done = 0u;
    d.op = ++g_dsa_op_seq;
    d.w_ready = init_w_ready;
    d.w_free = 0u;
    FENCE();
    volatile NcDecMailbox &m = mb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = wcmd;
    FENCE();
    m.go = seq;
    FENCE();
    return seq;
}

static inline void dec_wait_dsa_op(uint32_t seq) {
    volatile NcDecMailbox &m = mb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
}

static uint32_t g_gdp_op_seq = 0u;

static inline volatile NcGdpOpDesc &gdp_op_desc() {
    return *(volatile NcGdpOpDesc *)NC_GDP_OP_ADDR;
}

static inline uint32_t dec_launch_gdp_op(uint32_t wcmd) {
    invalidate_mvmul_cfg();
    volatile NcGdpOpDesc &d = gdp_op_desc();
    d.sem_init_done = 0u;
    d.op = ++g_gdp_op_seq;
    d.w_ready = 0u;
    d.w_free = 0u;
    d.o_ready = 0u;
    d.o_free = 0u;
    FENCE();
    volatile NcDecMailbox &m = mb();
    const uint32_t seq = ++g_worker_seq;
    m.cmd = wcmd;
    FENCE();
    m.go = seq;
    FENCE();
    return seq;
}

static inline void dec_wait_gdp_op(uint32_t seq) {
    dec_wait_dsa_op(seq);
}

static inline void gdp_noc0_drain(uint32_t rd_issued) {
    while (PHYS_RD32(kNoc0RdResp) != rd_issued) {
    }
    FENCE();
}

static inline void gdp_noc1_write_chunked(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                          uint32_t vc, uint32_t &wr_issued) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    g_noc1_active |= (1u << 14u);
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

static inline void gdp_noc1_drain(uint32_t wr_issued) {
    while (PHYS_RD32(kNoc1WrAck) != wr_issued) {
    }
    FENCE();
}

} // namespace nc_dec
