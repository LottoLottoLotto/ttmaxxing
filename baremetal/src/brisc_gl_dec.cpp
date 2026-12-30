// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 1-chip Blackhole P150 persistent 5-RISC bare-metal decode firmware for Muse-Glimmer-1.5-30B.
// Enforces all Blackhole Hardware Laws:
//   1. Zero fdiv / fsqrt / fcvt.w.s.*rtz (gl_math_rv.h).
//   2. Per-core 16-byte arrival slots for 120-core sync_chip() (never single-word posted atomic inc).
//   3. 16-byte alignment on all NOC0 writes/multicasts; never self-write via NOC0 (local copy for rank 0).
//   4. Strict NOC0 DRAM reads (< 8 in-flight, capped at 6), strict NOC1 static-VC DRAM writes (< 4 in-flight).
//   5. Serialized Tensix worker thread_setup() + cfg(185, 0x1E).
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "gl_dec_common.h"
#include "gl_math_rv.h"

extern "C" void *memset(void *dst, int v, unsigned int n) {
    auto *p = (uint8_t *)dst;
    for (unsigned int i = 0u; i < n; ++i) {
        p[i] = uint8_t(v);
    }
    return dst;
}

extern "C" void *memcpy(void *dst, const void *src, unsigned int n) {
    auto *d = (uint8_t *)dst;
    const auto *s = (const uint8_t *)src;
    for (unsigned int i = 0u; i < n; ++i) {
        d[i] = s[i];
    }
    return dst;
}

namespace {

constexpr uint32_t kNoc0 = 0xFFB20000u;
constexpr uint32_t kNoc1 = 0xFFB30000u;
constexpr uint32_t kNocOutIdBase = 0x240u;
constexpr uint32_t kNoc0WrAck = kNoc0 + 0x204u;
constexpr uint32_t kNoc0RdResp = kNoc0 + 0x208u;
constexpr uint32_t kNoc0PostedSent = kNoc0 + 0x22Cu;
constexpr uint32_t kNoc1WrAck = kNoc1 + 0x204u;
constexpr uint32_t kNoc1PostedSent = kNoc1 + 0x22Cu;

constexpr uint32_t kSoftReset = 0xFFB121B0u;
constexpr uint32_t kTrisc0Pc = 0xFFB12228u;
constexpr uint32_t kTrisc1Pc = 0xFFB1222Cu;
constexpr uint32_t kTrisc2Pc = 0xFFB12230u;
constexpr uint32_t kTriscPcOvr = 0xFFB12234u;
constexpr uint32_t kNcriscPc = 0xFFB12238u;
constexpr uint32_t kNcriscPcOvr = 0xFFB1223Cu;
constexpr uint32_t kSubResetBits = 0x40000u | 0x7000u;

constexpr float kInvDim = 1.0f / float(GL_DIM);
constexpr float kInvHeadDim = 1.0f / float(GL_HEAD_DIM);
constexpr float kAttnScale = 0.3420629084110260f;       // 3.87 / sqrt(128)
constexpr float kDflashAttnScale = 0.08838834764831845f; // 1.0 / sqrt(128)
constexpr float kLogitPreScale = 0.009805806756909202f; // 0.19611613513818404 / 20.0
constexpr float kLogitSoftcap = 20.0f;

static uint32_t g_sync_epoch = 0u;
uint32_t g_x_ready_ep = 0u;
static uint32_t g_worker_seq = 0u;
static uint32_t g_mvmul_cfg_key = 0xFFFFFFFFu;
static uint32_t g_my_noc0 = 0u;
static uint32_t g_my_noc1 = 0u;

static inline const volatile GlDecCfg &cfg_ro() {
    return *(const volatile GlDecCfg *)GL_CFG_ADDR;
}

static inline volatile GlDecCmd &cmd_rw() {
    return *(volatile GlDecCmd *)GL_CMD_ADDR;
}

static inline const volatile GlLayerDesc &layer_ro(uint32_t l) {
    return ((const volatile GlLayerDesc *)GL_LAYERS_ADDR)[l];
}

static inline const volatile GlDflashDesc &dflash_ro() {
    return *(const volatile GlDflashDesc *)GL_DFLASH_DESC_ADDR;
}

static inline volatile GlMailbox &mb() {
    return *(volatile GlMailbox *)GL_MB_ADDR;
}

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline void ten_cfg(uint32_t reg, uint32_t val) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, val);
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

static inline bool noc_id_idle(uint32_t base, uint32_t id) {
    return (PHYS_RD32(base + kNocOutIdBase + id * 4u) & 0xFFu) == 0u;
}

static inline void copy_u32(uint32_t dst_addr, uint32_t src_addr, uint32_t n_words) {
    auto *d = (uint32_t *)dst_addr;
    const auto *s = (const uint32_t *)src_addr;
    for (uint32_t i = 0u; i < n_words; ++i) {
        d[i] = s[i];
    }
}

// ---- NOC0 / NOC1 primitives (Hard Laws #2, #3, #4) ----

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_raw(uint32_t src_coord, uint32_t src_addr,
                                                                  uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                  uint32_t vc) {
    const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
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
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        const uint32_t exp = PHYS_RD32(kNoc0RdResp) + 1u;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, ch, 8u, 0u);
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - exp) < 0) {
        }
        off += ch;
    }
    while (!noc_id_idle(kNoc0, 8u)) {
    }
    FENCE();
}

static inline void noc0_read_chunked(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                     uint32_t id, uint32_t vc, uint32_t &rd_issued) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        // Hard Law #4: strictly < 8 in-flight DRAM reads per core (cap at 6)
        while ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6u) {
        }
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, ch, id, vc);
        ++rd_issued;
        off += ch;
    }
}

// Pipelined synchronous DRAM read on NOC0 (up to 6 x 16 KiB reads in flight, tag 8u).
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_fast(uint32_t src_coord, uint32_t src_addr,
                                                                  uint32_t dst_l1, uint32_t bytes) {
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(src_coord, src_addr, dst_l1, bytes, 8u, 0u, rd_issued);
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
    }
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0) {
    }
    while (!noc_id_idle(kNoc0, 8u)) {
    }
    FENCE();
}

// Non-blocking L1->L1 write on NOC0 (tag 9u). Caller must call noc0_wait_writes() before reusing src_l1 or syncing.
static inline void noc0_write_nb(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    if (dst_coord == cfg_ro().my_noc0 || dst_coord == g_my_noc0) {
        if (dst_addr != src_l1) {
            copy_u32(dst_addr, src_l1, bytes >> 2);
        }
        return;
    }
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc0_wait_writes() {
    while (PHYS_RD32(kNoc0 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
    }
    while (!noc_id_idle(kNoc0, 9u)) {
    }
    FENCE();
}

// Pipelined KV pair read from DRAM (issues K on id=0 and V on id=1 back-to-back).
static inline void noc0_read_kv_pair_nb2(uint32_t src_noc0, uint32_t k_dram, uint32_t v_dram, uint32_t k_l1,
                                         uint32_t v_l1, uint32_t k_bytes, uint32_t v_bytes) {
    const uint32_t vc = cfg_ro().bank_sub & 3u;
    noc0_read_raw(src_noc0, k_dram, k_l1, k_bytes, 0u, vc);
    noc0_read_raw(src_noc0, v_dram, v_l1, v_bytes, 1u, vc);
}

static inline void noc0_read_kv_pair_nb(uint32_t src_noc0, uint32_t k_dram, uint32_t v_dram, uint32_t k_l1,
                                        uint32_t v_l1, uint32_t bytes) {
    noc0_read_kv_pair_nb2(src_noc0, k_dram, v_dram, k_l1, v_l1, bytes, bytes);
}

static inline void noc0_wait_kv_pair() {
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
    }
    while (!noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u)) {
    }
    FENCE();
}

static inline void noc0_read_kv_pair(uint32_t src_noc0, uint32_t k_dram, uint32_t v_dram, uint32_t k_l1, uint32_t v_l1,
                                     uint32_t bytes) {
    noc0_read_kv_pair_nb(src_noc0, k_dram, v_dram, k_l1, v_l1, bytes);
    noc0_wait_kv_pair();
}

// Synchronous L1->L1 write on NOC0. Never self-writes via NOC0 (local copy if dst_coord == my_noc0).
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_write_sync(uint32_t dst_coord, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes) {
    if (dst_coord == cfg_ro().my_noc0 || dst_coord == g_my_noc0) {
        if (dst_addr != src_l1) {
            copy_u32(dst_addr, src_l1, bytes >> 2);
        }
        FENCE();
        return;
    }
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t exp = PHYS_RD32(kNoc0WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
        PHYS_WR32(base + NOC_PACKET_TAG, 9u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - exp) < 0) {
        }
        off += ch;
    }
    while (!noc_id_idle(kNoc0, 9u)) {
    }
    FENCE();
}

// Pipelined NOC1 DRAM write (Hard Law #4: caller keeps < 4 in-flight; tag 14u, static VC 1).
static inline void noc1_write_nb(uint32_t dst_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                 uint32_t &wr_issued, uint32_t vc = 0u) {
    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 3u) {
    }
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc1);
    PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (((vc & 3u) | 1u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    ++wr_issued;
}

static inline void noc1_wait_writes(uint32_t wr_issued) {
    while (PHYS_RD32(kNoc1 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_issued) < 0) {
    }
    while (!noc_id_idle(kNoc1, 14u)) {
    }
    FENCE();
}

// Synchronous DRAM write on NOC1 static VC (Hard Law #4: NEVER pass NOC0 coords here!).
[[gnu::noinline, gnu::optimize("Os")]] static void noc1_write_sync(uint32_t dst_noc1, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes, uint32_t vc = 0u) {
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        const uint32_t exp = PHYS_RD32(kNoc1WrAck) + 1u;
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc1);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
        }
        while (PHYS_RD32(kNoc1WrAck) != exp) {
        }
        off += ch;
    }
    while (!noc_id_idle(kNoc1, 14u)) {
    }
    FENCE();
}

// Pipelined 16 KiB DRAM read (NOC0 cmd_buf 0, tags 4..7) overlapped with 1-rect posted VC4 multicast (noc cmd_buf 3)!
[[gnu::noinline, gnu::optimize("Os")]] static void noc_read_and_mcast_rect(uint32_t noc, uint32_t rect_coord,
                                                                           bool do_mcast, uint32_t src_dram_noc0,
                                                                           uint32_t src_dram_addr, uint32_t l1_addr,
                                                                           uint32_t bytes) {
    if (bytes == 0u) return;
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t n_blk = (bytes + 16383u) >> 14;
    if (!do_mcast || c.num_cores <= 1u) {
        noc0_read_fast(src_dram_noc0, src_dram_addr, l1_addr, bytes);
        return;
    }
    const uint32_t mbase = noc + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = (noc == kNoc0) ? g_my_noc0 : g_my_noc1;
    const uint32_t posted_reg = (noc == kNoc0) ? kNoc0PostedSent : kNoc1PostedSent;
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);

    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t posted = PHYS_RD32(posted_reg);
    uint32_t rd_target[4]{};
    uint32_t issued = 0u, cast_idx = 0u;
    while (cast_idx < n_blk) {
        while (issued < n_blk && (issued - cast_idx) < 4u) {
            const uint32_t off = issued << 14;
            const uint32_t rem = bytes - off;
            const uint32_t ch = (rem > 16384u) ? 16384u : rem;
            const uint32_t tag = 4u + (issued & 3u);
            noc0_read_raw(src_dram_noc0, src_dram_addr + off, l1_addr + off, ch, tag, 0u);
            ++rd_issued;
            rd_target[issued & 3u] = rd_issued;
            ++issued;
        }
        const uint32_t tag = 4u + (cast_idx & 3u);
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_target[cast_idx & 3u]) < 0 || !noc_id_idle(kNoc0, tag)) {
        }
        const uint32_t off = cast_idx << 14;
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > 16384u) ? 16384u : rem;
        while (PHYS_RD32(mbase + NOC_CMD_CTRL) != 0u) {
        }
        PHYS_WR32(mbase + NOC_TARG_ADDR_LO, l1_addr + off);
        PHYS_WR32(mbase + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(mbase + NOC_TARG_ADDR_HI, self_coord);
        PHYS_WR32(mbase + NOC_RET_ADDR_LO, l1_addr + off);
        PHYS_WR32(mbase + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(mbase + NOC_RET_ADDR_HI, rect_coord);
        PHYS_WR32(mbase + NOC_PACKET_TAG, 0u);
        PHYS_WR32(mbase + NOC_CTRL, kMcastCtrl);
        PHYS_WR32(mbase + NOC_AT_LEN_BE, ch);
        PHYS_WR32(mbase + NOC_CMD_CTRL, 1u);
        ++posted;
        ++cast_idx;
    }
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
    }
    while ((int32_t)(PHYS_RD32(posted_reg) - posted) < 0) {
    }
    FENCE();
}

static inline void noc_mcast_rect_16(uint32_t noc, uint32_t rect_coord, uint32_t l1_addr) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t mbase = noc + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = (noc == kNoc0) ? g_my_noc0 : g_my_noc1;
    const uint32_t posted_reg = (noc == kNoc0) ? kNoc0PostedSent : kNoc1PostedSent;
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);
    const uint32_t posted = PHYS_RD32(posted_reg) + 1u;
    while (PHYS_RD32(mbase + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(mbase + NOC_TARG_ADDR_LO, l1_addr);
    PHYS_WR32(mbase + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(mbase + NOC_TARG_ADDR_HI, self_coord);
    PHYS_WR32(mbase + NOC_RET_ADDR_LO, l1_addr);
    PHYS_WR32(mbase + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(mbase + NOC_RET_ADDR_HI, rect_coord);
    PHYS_WR32(mbase + NOC_PACKET_TAG, 0u);
    PHYS_WR32(mbase + NOC_CTRL, kMcastCtrl);
    PHYS_WR32(mbase + NOC_AT_LEN_BE, 16u);
    PHYS_WR32(mbase + NOC_CMD_CTRL, 1u);
    while ((int32_t)(PHYS_RD32(posted_reg) - posted) < 0) {
    }
    FENCE();
}

// Posted VC4 multicast from Core 0 across all disjoint column-run rectangles (src excluded).
[[gnu::noinline, gnu::optimize("Os")]] static void noc0_mcast_all(uint32_t dst_l1, uint32_t src_l1, uint32_t bytes,
                                                                   bool copy_self = false) {
    const volatile GlDecCfg &c = cfg_ro();
    if (copy_self && dst_l1 != src_l1) {
        copy_u32(dst_l1, src_l1, bytes >> 2);
        FENCE();
    }
    if (c.num_cores <= 1u) {
        return;
    }
    const uint32_t base = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);
    const uint32_t nr = c.num_rects;
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        const uint32_t x0 = c.rects[ri][0];
        const uint32_t y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2];
        const uint32_t y1 = c.rects[ri][3];
        if (x0 == x1 && y0 == y1) {
            continue;
        }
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
        while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted) < 0) {
        }
    }
    FENCE();
}

// Hard Law #2 compliant 120-core barrier: per-core 16-byte arrival slot + NOC0 write + mcast release.
[[gnu::noinline, gnu::optimize("Os")]] static void sync_chip() {
    const volatile GlDecCfg &c = cfg_ro();
    if (c.num_cores <= 1u) {
        return;
    }
    const uint32_t ep = ++g_sync_epoch;
    volatile uint32_t *go_slot = (volatile uint32_t *)GL_SYNC_GO_ADDR;
    volatile uint32_t *ep_buf = (volatile uint32_t *)(GL_SYNC_GO_ADDR + 16u);
    ep_buf[0] = ep;
    ep_buf[1] = 0u;
    ep_buf[2] = 0u;
    ep_buf[3] = 0u;
    FENCE();

    if (c.core_rank == 0u) {
        const uint32_t nc = c.num_cores;
        for (uint32_t r = 1u; r < nc; ++r) {
            volatile uint32_t *arr = (volatile uint32_t *)(GL_SYNC_ARR_ADDR + r * 16u);
            while (*arr < ep) {
                FENCE();
            }
        }
        go_slot[0] = ep;
        go_slot[1] = 0u;
        go_slot[2] = 0u;
        go_slot[3] = 0u;
        FENCE();
        noc0_mcast_all(GL_SYNC_GO_ADDR, GL_SYNC_GO_ADDR, 16u, false);
    } else {
        noc0_write_sync(c.lead_noc0, GL_SYNC_ARR_ADDR + c.core_rank * 16u, GL_SYNC_GO_ADDR + 16u, 16u);
        while (*go_slot < ep) {
            FENCE();
        }
    }
    FENCE();
}

// ---- Worker boot & Tensix MVMUL ----

static void boot_workers() {
    PHYS_WR32(kNoc0 + 0x100u, PHYS_RD32(kNoc0 + 0x100u) | (1u << 16));
    PHYS_WR32(kNoc1 + 0x100u, PHYS_RD32(kNoc1 + 0x100u) & ~(1u << 16));
    PHYS_WR32(kNoc0 + 0x060u, 0xFFFFu);
    PHYS_WR32(kNoc1 + 0x060u, 0xFFFFu);

    ten_cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) {
        ten_cfg(reg, 0u);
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
    ten_cfg(59u, 0x00000100u);
    ten_cfg(68u, 0x00000000u);
    ten_cfg(84u, 0x00400040u);
    ten_cfg(92u, 0x00000000u);
    ten_cfg(113u, 0x00000008u);

    auto *mb_w = (volatile uint32_t *)GL_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(GlMailbox) / 4u; ++i) {
        mb_w[i] = 0u;
    }

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();

    PHYS_WR32(kNcriscPc, GL_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, GL_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, GL_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, GL_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    // Hardware Law #5: cfg(185, 0x1E)
    ten_cfg(185u, 0x1Eu);
    FENCE();

    PHYS_WR32(kSoftReset, sr0 & ~kSubResetBits);
    FENCE();

    volatile GlMailbox &m = mb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.heartbeat[r] == 0u) {
            FENCE();
        }
    }
}

static void setup_mvmul_cfg(uint32_t wfmt, uint32_t num_rows, bool act_bfp8 = false) {
    const uint32_t key = (uint32_t(act_bfp8) << 16) | (wfmt << 8) | num_rows;
    if (key == g_mvmul_cfg_key) {
        return;
    }
    const uint32_t wdf = (wfmt == GL_WFMT_BFP4 || wfmt == GL_WFMT_BFP4_NT)     ? uint32_t(DataFormat::BFP4)
                         : (wfmt == GL_WFMT_BF16_T || wfmt == GL_WFMT_BF16_NT) ? uint32_t(DataFormat::BF16)
                                                                               : uint32_t(DataFormat::BFP8);
    const uint32_t transpose =
        (wfmt == GL_WFMT_BF16_NT || wfmt == GL_WFMT_BFP4_NT || wfmt == GL_WFMT_BFP8_NT) ? 0u : 1u;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t xdf = act_bfp8 ? uint32_t(DataFormat::BFP8) : bf16;
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    ten_cfg(1u, (wdf << 17) | (xdf << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wdf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, 0x00000001u); // FP32 output pack
    ten_cfg(71u, 0u);
    ten_cfg(72u, wdf | (transpose << 8));
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    if (act_bfp8) {
        ten_cfg(112u, (16u << 16) | 0x10u | xdf);
        ten_cfg(113u, (4u << 16) | 16u); // 4 faces (64x16) BFP8 = 64B exp + 1024B dat = 1088 B
        ten_cfg(120u, xdf);
        ten_cfg(121u, 0x03u);
    } else {
        const uint32_t u1_stride = (num_rows == 1u) ? 64u : ((num_rows == 16u) ? 1024u : 512u);
        ten_cfg(112u, (u1_stride << 16) | 0x10u | bf16);
        ten_cfg(113u, (num_rows == 16u) ? 0x08u : 0u);
        ten_cfg(120u, bf16);
        ten_cfg(121u, 0x03u);
    }
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
    g_mvmul_cfg_key = key;
}

// Compute strip range [s0, s1) assigned to this core on its DRAM bank (`spb` strips per bank).
static inline void my_bank_range(uint32_t spb, uint32_t &s0, uint32_t &s1) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t sub = c.bank_sub;
    const uint32_t bw = c.bank_workers;
    s0 = (spb * sub) / bw;
    s1 = (spb * (sub + 1u)) / bw;
}

// Run 5-RISC lockstep DRAM-streaming MVMUL for contiguous local strips [s0..s1) on this core's DRAM bank.
// Outputs FP32 strips to GL_LOCAL_OUT_ADDR, stride = num_rows * 64 bytes ([r][16] FP32 per strip).
[[gnu::noinline]] static void run_mvmul_range(uint32_t bank_dram_base, uint32_t s0, uint32_t s1, uint32_t k_tiles, uint32_t strip_bytes,
                            uint32_t wfmt, uint32_t num_rows) {
    if (s1 <= s0) {
        return;
    }
    const uint32_t n_strips = s1 - s0;
    const volatile GlDecCfg &c = cfg_ro();
    volatile GlMailbox &m = mb();
    setup_mvmul_cfg(wfmt, num_rows);

    const uint32_t stride = (strip_bytes + 4095u) & ~4095u;
    uint32_t ring_slots = GL_W_RING_BYTES / stride;
    if (ring_slots > 4u) {
        ring_slots = 4u;
    }
    if (ring_slots < 2u) {
        ring_slots = 2u;
    }

    m.cmd = GL_WCMD_MVMUL;
    m.num_strips = n_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = num_rows;
    m.w_ring_slots = ring_slots;
    m.w_ring_stride = stride;
    m.out_base_l1 = GL_LOCAL_OUT_ADDR;
    m.out_stride = num_rows * 64u;
    m.x_act_addr = GL_X_ACT_ADDR;
    m.w_base_l1 = GL_W_RING_ADDR;
    m.num_sub = 1u;
    m.x_sub_stride = 0u;
    m.pack_l1_acc = 0u;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();

    uint32_t issued = 0u;
    uint32_t landed = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t slot_rd_target[4]{};
    const uint32_t max_inflight = (strip_bytes > 32768u) ? 2u : ring_slots;
    const uint32_t vc = c.bank_sub & 3u;
    const uint32_t src_coord = c.dram_noc0;
    uint32_t iss_slot = 0u;
    uint32_t lnd_slot = 0u;

    while (landed < n_strips) {
        while (issued < n_strips && (issued - landed) < max_inflight &&
               (issued < ring_slots || m.w_free > (issued - ring_slots))) {
            const uint32_t ls = s0 + issued;
            noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes,
                              GL_W_RING_ADDR + iss_slot * stride, strip_bytes, iss_slot, vc, rd_issued);
            slot_rd_target[iss_slot] = rd_issued;
            if (++iss_slot == ring_slots) {
                iss_slot = 0u;
            }
            ++issued;
        }
        while (landed < issued) {
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lnd_slot]) < 0 || !noc_id_idle(kNoc0, lnd_slot)) {
                break;
            }
            ++landed;
            m.w_ready = landed;
            FENCE();
            if (++lnd_slot == ring_slots) {
                lnd_slot = 0u;
            }
        }
    }

    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
}

// Pure L1-to-L1 32-lane Tensix SFPU vector op (ADD_F32, SWIGLU_BF16, GATED_O_F32/BF16)!
static inline uint32_t launch_local_vec_async(uint32_t mode, uint32_t count, uint32_t n_rows, uint32_t src0,
                                              uint32_t src1, uint32_t out, uint32_t stride0 = 0u, uint32_t stride1 = 0u,
                                              uint32_t out_stride = 0u) {
    if (count == 0u || n_rows == 0u) return 0u;
    volatile GlMailbox &m = mb();
    m.cmd = GL_WCMD_VEC;
    m.vec_mode = mode;
    m.vec_count = count;
    m.vec_rows = n_rows;
    m.vec_src0 = src0;
    m.vec_src1 = src1;
    m.vec_out = out;
    m.vec_stride0 = stride0;
    m.vec_stride1 = stride1;
    m.vec_out_stride = out_stride;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    return seq;
}

static inline void wait_local_vec(uint32_t seq) {
    if (seq == 0u) return;
    volatile GlMailbox &m = mb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
    g_mvmul_cfg_key = 0xFFFFFFFFu;
}

static void run_local_vec(uint32_t mode, uint32_t count, uint32_t n_rows, uint32_t src0, uint32_t src1, uint32_t out,
                          uint32_t stride0 = 0u, uint32_t stride1 = 0u, uint32_t out_stride = 0u) {
    wait_local_vec(launch_local_vec_async(mode, count, n_rows, src0, src1, out, stride0, stride1, out_stride));
}

// Async launch of pure L1-to-L1 Tensix FPU BF16 matmul (lets BRISC overlap V-packing with Q@K^T!)
static uint32_t launch_local_bf16_matmul(uint32_t w_base_l1, uint32_t x_base_l1, uint32_t out_base_l1,
                                         uint32_t num_strips, uint32_t k_tiles, uint32_t strip_bytes, uint32_t wfmt,
                                         uint32_t num_sub = 1u, uint32_t x_sub_stride = 0u) {
    volatile GlMailbox &m = mb();
    setup_mvmul_cfg(wfmt, 8u);
    m.cmd = GL_WCMD_MVMUL;
    m.num_strips = num_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = 8u;
    m.w_ring_slots = num_strips;
    m.w_ring_stride = strip_bytes;
    m.out_base_l1 = out_base_l1;
    m.out_stride = 8u * 64u;
    m.x_act_addr = x_base_l1;
    m.w_base_l1 = w_base_l1;
    m.num_sub = num_sub;
    m.x_sub_stride = x_sub_stride;
    m.pack_l1_acc = 0u;
    m.w_ready = num_strips;
    m.w_free = 0u;
    m.out_ready = 0u;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    return seq;
}

static inline void wait_local_workers(uint32_t seq) {
    volatile GlMailbox &m = mb();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
    FENCE();
}

// Pure L1-to-L1 Tensix FPU BF16 matmul (num_rows = 8, num_sub = 1..8) for ultra-fast FlashAttention (Q@K^T and P@V)!
static void run_local_bf16_matmul(uint32_t w_base_l1, uint32_t x_base_l1, uint32_t out_base_l1, uint32_t num_strips,
                                  uint32_t k_tiles, uint32_t strip_bytes, uint32_t wfmt, uint32_t num_sub = 1u,
                                  uint32_t x_sub_stride = 0u) {
    const uint32_t seq = launch_local_bf16_matmul(w_base_l1, x_base_l1, out_base_l1, num_strips, k_tiles, strip_bytes,
                                                  wfmt, num_sub, x_sub_stride);
    wait_local_workers(seq);
}

// ---- Sharded FP32 RMSNorm + optional residual add + optional X_ACT build & mcast ----
// Each core owns dim strips [d0..d1) of GL_DIM_SPB=52 on its bank `ch`, representing global strips g = ch + 8*ls.
// `src_is_local_out`: false => read from GL_RESID_SHARD_ADDR (stride = m_rows * 16 floats per strip? No: [ls][r][16]!)
// Let's standardize shard layout: BOTH GL_RESID_SHARD_ADDR and GL_LOCAL_OUT_ADDR use strip-major layout
//   strip i (0..my_n-1), row r (0..R-1), elem k (0..15): offset = (i * R + r) * 16 + k!
// That way GL_LOCAL_OUT_ADDR directly matches TRISC2's exact packed layout with ZERO copy!
static void sharded_rmsnorm(const float *src_base, uint32_t norm_dram_addr, float eps, uint32_t m_rows,
                            uint32_t R, bool add_to_resid, bool build_xact, float *save_norm_shard = nullptr) {
    const volatile GlDecCfg &c = cfg_ro();
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_mine = d1 - d0;
    const uint32_t ch = c.dram_bank;

    // 1. Load this core's norm_w strips from DRAM ch 0 into GL_NORM_SHARD_ADDR
    // Launch non-blocking pipelined norm weight reads (<=4 reads on tag 4u) overlapped with SUMSQ + all-reduce!
    auto *nw = (float *)GL_NORM_SHARD_ADDR;
    uint32_t nw_rd_target = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, norm_dram_addr + g * 64u, GL_NORM_SHARD_ADDR + i * 64u, 64u, 4u, 0u);
        ++nw_rd_target;
    }

    // 2. Compute local sum_sq for each active row r in [0..m_rows-1]
    auto *ss_tmp = (float *)(GL_SYNC_GO_ADDR + 64u);
    for (uint32_t r = 0u; r < GL_MAX_M; ++r) {
        ss_tmp[r] = 0.0f;
    }
    if (R == 8u && n_mine > 0u && n_mine <= 4u) {
        constexpr uint32_t kSumSqOutL1 = GL_QKV_L1_ADDR + 0x2000u;
        run_local_vec(GL_VEC_SUMSQ_16, n_mine, 8u, uint32_t(src_base), 0u, kSumSqOutL1, 8u * 64u, 0u, 0u);
        const auto *so = (const float *)kSumSqOutL1;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            ss_tmp[r] = so[r * 16u];
        }
    } else {
        for (uint32_t i = 0u; i < n_mine; ++i) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float *p = src_base + (i * R + r) * 16u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    acc += p[k] * p[k];
                }
                ss_tmp[r] += acc;
            }
        }
    }
    FENCE();

    // 3. Gather 32B partial sum_sq to Core 0 -> compute inv_rms -> mcast 32B to all cores
    noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + c.core_rank * 32u, GL_SYNC_GO_ADDR + 64u, 32u);
    sync_chip();

    if (c.core_rank == 0u) {
        auto *inv_out = (float *)(GL_SYNC_GO_ADDR + 32u);
        uint32_t rem_c = c.num_cores;
        if (R == 8u && rem_c == 120u) {
            run_local_vec(GL_VEC_ADD_F32, 1u, 28u, GL_REDUCE_BUF_ADDR, GL_REDUCE_BUF_ADDR + 64u * 32u, GL_REDUCE_BUF_ADDR);
            run_local_vec(GL_VEC_ADD_F32, 1u, 16u, GL_REDUCE_BUF_ADDR, GL_REDUCE_BUF_ADDR + 32u * 32u, GL_REDUCE_BUF_ADDR);
            run_local_vec(GL_VEC_ADD_F32, 1u, 8u,  GL_REDUCE_BUF_ADDR, GL_REDUCE_BUF_ADDR + 16u * 32u, GL_REDUCE_BUF_ADDR);
            run_local_vec(GL_VEC_ADD_F32, 1u, 4u,  GL_REDUCE_BUF_ADDR, GL_REDUCE_BUF_ADDR + 8u * 32u,  GL_REDUCE_BUF_ADDR);
            rem_c = 8u;
        }
        for (uint32_t r = 0u; r < m_rows; ++r) {
            float tot = 0.0f;
            for (uint32_t cr = 0u; cr < rem_c; ++cr) {
                tot += ((const float *)(GL_REDUCE_BUF_ADDR + cr * 32u))[r];
            }
            inv_out[r] = gl_rv::fast_rsqrt(tot * kInvDim + eps);
        }
        FENCE();
        noc0_mcast_all(GL_SYNC_GO_ADDR + 32u, GL_SYNC_GO_ADDR + 32u, 32u, false);
    }
    sync_chip();
    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - nw_rd_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
        }
        FENCE();
    }

    const auto *inv_rms = (const float *)(GL_SYNC_GO_ADDR + 32u);
    auto *resid = (float *)GL_RESID_SHARD_ADDR;

    if (R == 8u && save_norm_shard == nullptr && n_mine > 0u && n_mine <= 4u && (add_to_resid || build_xact)) {
        constexpr uint32_t kIrBcastL1 = GL_QKV_L1_ADDR + 0x2000u;
        constexpr uint32_t kWQuadL1   = GL_QKV_L1_ADDR + 0x3000u;
        // Pure integer broadcasts (ZERO soft-float!)
        auto *ir_u32 = (uint32_t *)kIrBcastL1;
        const auto *ir_src = (const uint32_t *)inv_rms;
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t v = (r < m_rows) ? ir_src[r] : 0u;
            uint32_t *dst = ir_u32 + r * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dst[k] = v;
        }
        auto *wq_u32 = (uint32_t *)kWQuadL1;
        const auto *nw_u32 = (const uint32_t *)nw;
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t *ws = nw_u32 + i * 16u;
            for (uint32_t cp = 0u; cp < 4u; ++cp) {
                uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
            }
        }
        FENCE();
        if (add_to_resid) {
            run_local_vec(GL_VEC_RMS_RESID, n_mine, 8u, uint32_t(src_base), kIrBcastL1, GL_RESID_SHARD_ADDR,
                          8u * 64u, kWQuadL1, 8u * 64u);
        }
        if (build_xact) {
            run_local_vec(GL_VEC_RMS_BF16, n_mine, 8u, uint32_t(src_base), kIrBcastL1, GL_QKV_L1_ADDR,
                          8u * 64u, kWQuadL1, 256u);
            if (m_rows < 8u) {
                for (uint32_t i = 0u; i < n_mine; ++i) {
                    auto *z = (uint32_t *)(GL_QKV_L1_ADDR + i * 256u + m_rows * 32u);
                    const uint32_t nzw = (8u - m_rows) * 8u;
                    for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
                }
            }
            FENCE();
            for (uint32_t i = 0u; i < n_mine; ++i) {
                const uint32_t g = ch + 8u * (d0 + i);
                noc0_write_nb(c.lead_noc0, GL_X_ACT_ADDR + g * 256u, GL_QKV_L1_ADDR + i * 256u, 256u);
            }
            noc0_wait_writes();
            sync_chip();
            if (c.core_rank == 0u) {
                noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_DIM_STRIPS * 256u, false);
            }
            sync_chip();
        }
        return;
    }

    if (add_to_resid) {
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const float *w = nw + i * 16u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float ir = inv_rms[r];
                const float *s = src_base + (i * R + r) * 16u;
                float *dst = resid + (i * R + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dst[k] += s[k] * ir * w[k];
                }
            }
        }
    }

    if (save_norm_shard != nullptr) {
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const float *w = nw + i * 16u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float ir = inv_rms[r];
                const float *s = src_base + (i * R + r) * 16u;
                float *dst = save_norm_shard + (i * R + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dst[k] = s[k] * ir * w[k];
                }
            }
        }
    }

    if (build_xact) {
        const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const float *w = nw + i * 16u;
            auto *tile_buf = (uint16_t *)(GL_QKV_L1_ADDR + i * x_tile_bytes);
            for (uint32_t r = 0u; r < R; ++r) {
                uint16_t *td = tile_buf + r * 16u;
                if (r < m_rows) {
                    const float ir = inv_rms[r];
                    const float *s = src_base + (i * R + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        td[k] = gl_rv::f32_to_bf16(s[k] * ir * w[k]);
                    }
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        td[k] = 0u;
                    }
                }
            }
        }
        FENCE();
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            noc0_write_nb(c.lead_noc0, GL_X_ACT_ADDR + g * x_tile_bytes, GL_QKV_L1_ADDR + i * x_tile_bytes,
                          x_tile_bytes);
        }
        noc0_wait_writes();
        sync_chip();
        if (c.core_rank == 0u) {
            noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_DIM_STRIPS * x_tile_bytes, false);
        }
        sync_chip();
    }
}

// Fused (post_norm + resid_add + sum_sq(resid_new)) -> (next_norm -> X_ACT) for B=1..8 (R=1 and R=8)!
// Eliminates 104 SUMSQ launches + 104 sync_chip() barriers + 416 Core-0 ADD_F32 launches per 52-layer step!
static void sharded_rmsnorm_pair(const float *src_base, uint32_t post_norm_dram, float post_eps,
                                 uint32_t next_norm_dram, float next_eps, uint32_t m_rows, uint32_t R) {
    const volatile GlDecCfg &c = cfg_ro();
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_mine = d1 - d0;
    const uint32_t ch = c.dram_bank;
    const bool has_next = (next_norm_dram != 0u);

    auto allreduce_r1_or_r8 = [&](float eps) {
        if (R == 1u && c.num_cores == 120u) {
            // 8-bank parallel scalar reduce for 1 float (15 cores/bank -> 8 bank leaders -> Core 0): 5x faster than 120-to-1!
            noc0_write_sync(c.all_coords[ch], GL_REDUCE_BUF_ADDR + c.bank_sub * 16u, GL_SYNC_GO_ADDR + 64u, 16u);
            sync_chip();
            if (c.bank_sub == 0u) {
                float tot = 0.0f;
                const uint32_t bw = c.bank_workers;
                for (uint32_t s = 0u; s < bw; ++s) {
                    tot += *(const float *)(GL_REDUCE_BUF_ADDR + s * 16u);
                }
                *(float *)(GL_SYNC_GO_ADDR + 64u) = tot;
                FENCE();
                noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + (16u + ch) * 16u, GL_SYNC_GO_ADDR + 64u, 16u);
            }
            sync_chip();
            if (c.core_rank == 0u) {
                float tot = 0.0f;
                for (uint32_t b = 0u; b < 8u; ++b) {
                    tot += *(const float *)(GL_REDUCE_BUF_ADDR + (16u + b) * 16u);
                }
                *(float *)(GL_SYNC_GO_ADDR + 32u) = gl_rv::fast_rsqrt(tot * kInvDim + eps);
                FENCE();
                noc0_mcast_all(GL_SYNC_GO_ADDR + 32u, GL_SYNC_GO_ADDR + 32u, 16u, false);
            }
            sync_chip();
        } else if (R == 8u && c.num_cores == 120u) {
            // 1-barrier Core-0 SFPU tree reduce for <=8 floats (avoids extra sync_chip() + scalar 15x8 loop!)
            noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + c.core_rank * 32u, GL_SYNC_GO_ADDR + 64u, 32u);
            sync_chip();
            if (c.core_rank == 0u) {
                auto *inv_out = (float *)(GL_SYNC_GO_ADDR + 32u);
                run_local_vec(GL_VEC_ADD_F32, 1u, 28u, GL_REDUCE_BUF_ADDR, GL_REDUCE_BUF_ADDR + 64u * 32u,
                              GL_REDUCE_BUF_ADDR);
                run_local_vec(GL_VEC_ADD_F32, 1u, 16u, GL_REDUCE_BUF_ADDR, GL_REDUCE_BUF_ADDR + 32u * 32u,
                              GL_REDUCE_BUF_ADDR);
                run_local_vec(GL_VEC_ADD_F32, 1u, 8u, GL_REDUCE_BUF_ADDR, GL_REDUCE_BUF_ADDR + 16u * 32u,
                              GL_REDUCE_BUF_ADDR);
                run_local_vec(GL_VEC_ADD_F32, 1u, 4u, GL_REDUCE_BUF_ADDR, GL_REDUCE_BUF_ADDR + 8u * 32u,
                              GL_REDUCE_BUF_ADDR);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    float tot = 0.0f;
                    for (uint32_t cr = 0u; cr < 8u; ++cr) {
                        tot += ((const float *)(GL_REDUCE_BUF_ADDR + cr * 32u))[r];
                    }
                    inv_out[r] = gl_rv::fast_rsqrt(tot * kInvDim + eps);
                }
                FENCE();
                noc0_mcast_all(GL_SYNC_GO_ADDR + 32u, GL_SYNC_GO_ADDR + 32u, 32u, false);
            }
            sync_chip();
        } else {
            noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + c.core_rank * 32u, GL_SYNC_GO_ADDR + 64u, 32u);
            sync_chip();
            if (c.core_rank == 0u) {
                auto *inv_out = (float *)(GL_SYNC_GO_ADDR + 32u);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    float tot = 0.0f;
                    for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                        tot += ((const float *)(GL_REDUCE_BUF_ADDR + cr * 32u))[r];
                    }
                    inv_out[r] = gl_rv::fast_rsqrt(tot * kInvDim + eps);
                }
                FENCE();
                noc0_mcast_all(GL_SYNC_GO_ADDR + 32u, GL_SYNC_GO_ADDR + 32u, 32u, false);
            }
            sync_chip();
        }
    };

    // 1-All-Reduce Algebraic Dual-RMSNorm fast path for R==1 && has_next (cuts 6 barriers -> 3 barriers!)
    if (has_next && R == 1u && c.num_cores == 120u) {
        auto *nw1 = (float *)GL_NORM_SHARD_ADDR;
        auto *nw2 = (float *)(GL_NORM_SHARD_ADDR + 0x100u);
        uint32_t rd_target = PHYS_RD32(kNoc0RdResp);
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            noc0_read_raw(c.dram0_noc0, post_norm_dram + g * 64u, GL_NORM_SHARD_ADDR + i * 64u, 64u, 4u, 0u);
            ++rd_target;
            noc0_read_raw(c.dram0_noc0, next_norm_dram + g * 64u, GL_NORM_SHARD_ADDR + 0x100u + i * 64u, 64u, 4u, 0u);
            ++rd_target;
        }
        if (n_mine > 0u) {
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
            }
            FENCE();
        }
        float syy = 0.0f, sxx = 0.0f, sxu = 0.0f, suu = 0.0f;
        const auto *resid_c = (const float *)GL_RESID_SHARD_ADDR;
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const float *y = src_base + i * 16u;
            const float *x = resid_c + i * 16u;
            const float *w1 = nw1 + i * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float yv = y[k], xv = x[k], uv = yv * w1[k];
                syy += yv * yv;
                sxx += xv * xv;
                sxu += xv * uv;
                suu += uv * uv;
            }
        }
        auto *st4 = (float *)(GL_SYNC_GO_ADDR + 64u);
        st4[0] = syy; st4[1] = sxx; st4[2] = sxu; st4[3] = suu;
        FENCE();
        noc0_write_sync(c.all_coords[ch], GL_REDUCE_BUF_ADDR + c.bank_sub * 16u, GL_SYNC_GO_ADDR + 64u, 16u);
        sync_chip();
        if (c.bank_sub == 0u) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            const uint32_t bw = c.bank_workers;
            for (uint32_t s = 0u; s < bw; ++s) {
                const auto *p = (const float *)(GL_REDUCE_BUF_ADDR + s * 16u);
                t0 += p[0]; t1 += p[1]; t2 += p[2]; t3 += p[3];
            }
            st4[0] = t0; st4[1] = t1; st4[2] = t2; st4[3] = t3;
            FENCE();
            noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + (16u + ch) * 16u, GL_SYNC_GO_ADDR + 64u, 16u);
        }
        sync_chip();
        if (c.core_rank == 0u) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (uint32_t b = 0u; b < 8u; ++b) {
                const auto *p = (const float *)(GL_REDUCE_BUF_ADDR + (16u + b) * 16u);
                t0 += p[0]; t1 += p[1]; t2 += p[2]; t3 += p[3];
            }
            const float c1 = gl_rv::fast_rsqrt(t0 * kInvDim + post_eps);
            float n2 = t1 + (2.0f * c1) * t2 + (c1 * c1) * t3;
            if (n2 < 0.0f) n2 = 0.0f;
            const float c2 = gl_rv::fast_rsqrt(n2 * kInvDim + next_eps);
            auto *out2 = (float *)(GL_SYNC_GO_ADDR + 32u);
            out2[0] = c1; out2[1] = c2; out2[2] = 0.0f; out2[3] = 0.0f;
            FENCE();
            noc0_mcast_all(GL_SYNC_GO_ADDR + 32u, GL_SYNC_GO_ADDR + 32u, 16u, false);
        }
        sync_chip();
        const float c1 = ((const float *)(GL_SYNC_GO_ADDR + 32u))[0];
        const float c2 = ((const float *)(GL_SYNC_GO_ADDR + 32u))[1];
        auto *resid = (float *)GL_RESID_SHARD_ADDR;
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const float *y = src_base + i * 16u;
            const float *w1 = nw1 + i * 16u;
            const float *w2 = nw2 + i * 16u;
            float *dst = resid + i * 16u;
            auto *tbuf = (uint16_t *)(GL_QKV_L1_ADDR + i * 32u);
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float nv = dst[k] + y[k] * c1 * w1[k];
                dst[k] = nv;
                tbuf[k] = gl_rv::f32_to_bf16(nv * c2 * w2[k]);
            }
        }
        FENCE();
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            noc0_write_nb(c.lead_noc0, GL_X_ACT_ADDR + g * 32u, GL_QKV_L1_ADDR + i * 32u, 32u);
        }
        noc0_wait_writes();
        sync_chip();
        if (c.core_rank == 0u) {
            noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_DIM_STRIPS * 32u, false);
        }
        sync_chip();
        return;
    }

    // Phase 1: Prefetch post_norm_w overlapped with SUMSQ + allreduce
    auto *nw = (float *)GL_NORM_SHARD_ADDR;
    uint32_t nw_rd_target = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, post_norm_dram + g * 64u, GL_NORM_SHARD_ADDR + i * 64u, 64u, 4u, 0u);
        ++nw_rd_target;
    }

    auto *ss_tmp = (float *)(GL_SYNC_GO_ADDR + 64u);
    for (uint32_t r = 0u; r < GL_MAX_M; ++r) ss_tmp[r] = 0.0f;
    if (R == 8u && n_mine > 0u && n_mine <= 4u) {
        constexpr uint32_t kSumSqOutL1 = GL_QKV_L1_ADDR + 0x2000u;
        run_local_vec(GL_VEC_SUMSQ_16, n_mine, 8u, uint32_t(src_base), 0u, kSumSqOutL1, 8u * 64u, 0u, 0u);
        const auto *so = (const float *)kSumSqOutL1;
        for (uint32_t r = 0u; r < m_rows; ++r) ss_tmp[r] = so[r * 16u];
    } else {
        for (uint32_t i = 0u; i < n_mine; ++i) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float *p = src_base + (i * R + r) * 16u;
                float acc = 0.0f;
                for (uint32_t k = 0u; k < 16u; ++k) acc += p[k] * p[k];
                ss_tmp[r] += acc;
            }
        }
    }
    FENCE();
    allreduce_r1_or_r8(post_eps);

    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - nw_rd_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
        }
        FENCE();
    }

    // Launch async prefetch of next_norm_w into GL_NORM_SHARD_ADDR + 0x100u!
    uint32_t next_nw_target = PHYS_RD32(kNoc0RdResp);
    if (has_next && n_mine > 0u) {
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            noc0_read_raw(c.dram0_noc0, next_norm_dram + g * 64u, GL_NORM_SHARD_ADDR + 0x100u + i * 64u, 64u, 4u, 0u);
            ++next_nw_target;
        }
    }

    const auto *inv_rms = (const float *)(GL_SYNC_GO_ADDR + 32u);
    auto *resid = (float *)GL_RESID_SHARD_ADDR;

    if (R == 8u && n_mine > 0u && n_mine <= 4u) {
        constexpr uint32_t kIrBcastL1 = GL_QKV_L1_ADDR + 0x2000u;
        constexpr uint32_t kWQuadL1   = GL_QKV_L1_ADDR + 0x3000u;
        auto *ir_u32 = (uint32_t *)kIrBcastL1;
        const auto *ir_src = (const uint32_t *)inv_rms;
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t v = (r < m_rows) ? ir_src[r] : 0u;
            uint32_t *dst = ir_u32 + r * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dst[k] = v;
        }
        auto *wq_u32 = (uint32_t *)kWQuadL1;
        const auto *nw_u32 = (const uint32_t *)nw;
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t *ws = nw_u32 + i * 16u;
            for (uint32_t cp = 0u; cp < 4u; ++cp) {
                uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
            }
        }
        FENCE();
        if (has_next) {
            for (uint32_t r = 0u; r < GL_MAX_M; ++r) ss_tmp[r] = 0.0f;
            volatile GlMailbox &m = mb();
            m.w_base_l1 = GL_RESID_SHARD_ADDR;
            m.out_base_l1 = kIrBcastL1;
            run_local_vec(GL_VEC_RMS_RESID_SUMSQ, n_mine, 8u, uint32_t(src_base), kIrBcastL1, GL_RESID_SHARD_ADDR,
                          8u * 64u, kWQuadL1, 8u * 64u);
            const auto *so = (const float *)kIrBcastL1;
            for (uint32_t r = 0u; r < m_rows; ++r) ss_tmp[r] = so[r * 16u];
            FENCE();
            allreduce_r1_or_r8(next_eps);
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - next_nw_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
            }
            FENCE();
            const auto *nw2_u32 = (const uint32_t *)(GL_NORM_SHARD_ADDR + 0x100u);
            for (uint32_t i = 0u; i < n_mine; ++i) {
                const uint32_t *ws = nw2_u32 + i * 16u;
                for (uint32_t cp = 0u; cp < 4u; ++cp) {
                    uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
                }
            }
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t v = (r < m_rows) ? ir_src[r] : 0u;
                uint32_t *dst = ir_u32 + r * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = v;
            }
            FENCE();
            run_local_vec(GL_VEC_RMS_BF16, n_mine, 8u, GL_RESID_SHARD_ADDR, kIrBcastL1, GL_QKV_L1_ADDR, 8u * 64u,
                          kWQuadL1, 256u);
            if (m_rows < 8u) {
                for (uint32_t i = 0u; i < n_mine; ++i) {
                    auto *z = (uint32_t *)(GL_QKV_L1_ADDR + i * 256u + m_rows * 32u);
                    const uint32_t nzw = (8u - m_rows) * 8u;
                    for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
                }
            }
            FENCE();
            for (uint32_t i = 0u; i < n_mine; ++i) {
                const uint32_t g = ch + 8u * (d0 + i);
                noc0_write_nb(c.lead_noc0, GL_X_ACT_ADDR + g * 256u, GL_QKV_L1_ADDR + i * 256u, 256u);
            }
            noc0_wait_writes();
            sync_chip();
            if (c.core_rank == 0u) {
                noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_DIM_STRIPS * 256u, false);
            }
            sync_chip();
        } else {
            run_local_vec(GL_VEC_RMS_RESID, n_mine, 8u, uint32_t(src_base), kIrBcastL1, GL_RESID_SHARD_ADDR, 8u * 64u,
                          kWQuadL1, 8u * 64u);
        }
        return;
    }

    // R == 1 (or n_mine == 0): fused resid_new = resid + src*ir*w AND sum_sq(resid_new) in ONE loop!
    if (has_next) {
        for (uint32_t r = 0u; r < GL_MAX_M; ++r) ss_tmp[r] = 0.0f;
    }
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const float *w = nw + i * 16u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float ir = inv_rms[r];
            const float *s = src_base + (i * R + r) * 16u;
            float *dst = resid + (i * R + r) * 16u;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float nv = dst[k] + s[k] * ir * w[k];
                dst[k] = nv;
                if (has_next) acc += nv * nv;
            }
            if (has_next) ss_tmp[r] += acc;
        }
    }
    if (!has_next) {
        return;
    }
    FENCE();
    allreduce_r1_or_r8(next_eps);
    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - next_nw_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
        }
        FENCE();
    }
    const auto *nw2 = (const float *)(GL_NORM_SHARD_ADDR + 0x100u);
    const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const float *w = nw2 + i * 16u;
        auto *tile_buf = (uint16_t *)(GL_QKV_L1_ADDR + i * x_tile_bytes);
        for (uint32_t r = 0u; r < R; ++r) {
            uint16_t *td = tile_buf + r * 16u;
            if (r < m_rows) {
                const float ir = inv_rms[r];
                const float *s = resid + (i * R + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    td[k] = gl_rv::f32_to_bf16(s[k] * ir * w[k]);
                }
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) td[k] = 0u;
            }
        }
    }
    FENCE();
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_write_nb(c.lead_noc0, GL_X_ACT_ADDR + g * x_tile_bytes, GL_QKV_L1_ADDR + i * x_tile_bytes, x_tile_bytes);
    }
    noc0_wait_writes();
    sync_chip();
    if (c.core_rank == 0u) {
        noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_DIM_STRIPS * x_tile_bytes, false);
    }
    sync_chip();
}

// ---- 120-Core Parallel Attention: QK-norm + RoPE + Paged KV Write + FlashDecoding GQA + Sigmoid Gate ----
// Zero serial bottleneck on Core 0:
//   1. qkvg strips scatter directly to owning head cores (Q & Gate -> cores 0..31, K & V -> cores 32..33).
//   2. Cores 0..31 run QK-norm + RoPE on Q in parallel; Cores 32..33 run QK-norm + RoPE on K + write KV to DRAM.
//   3. FlashDecoding runs across 96..120 cores:
//        - m_rows == 1: 96 cores = 32 Q heads x 3 token-split partitions (each core handles 1 Q head x 1/3 tokens).
//        - m_rows >  1: 120 cores handle (slot r, head qh) tasks in parallel (<= 3 tasks/core at B=8!).
//   4. Cores 0..31 merge partials (if split), apply local sigmoid(Gate), pack X_ACT tiles -> Core 0 -> mcast.
struct alignas(16) FaPartial {
    float m;
    float l;
    uint32_t pad[2];
    float o[GL_HEAD_DIM]; // 512 B -> total 528 B
};
static_assert(sizeof(FaPartial) == 528u);

static inline void qk_norm_and_rope_128_w(float *v128, const float *w128, uint32_t is_global,
                                          const volatile float *rcos, const volatile float *rsin) {
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (uint32_t d = 0u; d < GL_HEAD_DIM; d += 4u) {
        const float a = v128[d + 0u], b = v128[d + 1u], c = v128[d + 2u], e = v128[d + 3u];
        ss0 += a * a;
        ss1 += b * b;
        ss2 += c * c;
        ss3 += e * e;
    }
    const float ir = gl_rv::fast_rsqrt(((ss0 + ss1) + (ss2 + ss3)) * kInvHeadDim + 1e-5f);
    if (is_global != 0u) {
        for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
            const float sc = (w128 != nullptr) ? (ir * w128[d]) : ir;
            v128[d] *= sc;
        }
    } else {
        for (uint32_t d = 0u; d < 64u; ++d) {
            const float sc0 = (w128 != nullptr) ? (ir * w128[d]) : ir;
            const float sc1 = (w128 != nullptr) ? (ir * w128[d + 64u]) : ir;
            const float x0 = v128[d] * sc0;
            const float x1 = v128[d + 64u] * sc1;
            const float cv = rcos[d];
            const float sv = rsin[d];
            v128[d] = x0 * cv - x1 * sv;
            v128[d + 64u] = x1 * cv + x0 * sv;
        }
    }
}

static inline void qk_norm_and_rope_128_nv(float *__restrict v128, uint32_t is_global,
                                           const float *__restrict rcos, const float *__restrict rsin) {
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (uint32_t d = 0u; d < GL_HEAD_DIM; d += 4u) {
        const float a = v128[d + 0u], b = v128[d + 1u], c = v128[d + 2u], e = v128[d + 3u];
        ss0 += a * a;
        ss1 += b * b;
        ss2 += c * c;
        ss3 += e * e;
    }
    const float ir = gl_rv::fast_rsqrt(((ss0 + ss1) + (ss2 + ss3)) * kInvHeadDim + 1e-5f);
    if (is_global != 0u) {
        for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
            v128[d] *= ir;
        }
    } else {
        for (uint32_t d = 0u; d < 64u; ++d) {
            const float x0 = v128[d] * ir;
            const float x1 = v128[d + 64u] * ir;
            const float cv = rcos[d];
            const float sv = rsin[d];
            v128[d] = x0 * cv - x1 * sv;
            v128[d + 64u] = x1 * cv + x0 * sv;
        }
    }
}

static inline void qk_norm_and_rope_128(float *v128, uint32_t is_global, const volatile float *rcos,
                                        const volatile float *rsin) {
    qk_norm_and_rope_128_w(v128, nullptr, is_global, rcos, rsin);
}

static inline int32_t f32_ord_bits(uint32_t u) {
    return (u & 0x80000000u) ? ~int32_t(u & 0x7FFFFFFFu) : int32_t(u);
}

// Fast 4x-unrolled online-softmax block scan over `nt` BF16 K/V rows in L1 for a single Q head.
[[gnu::noinline]] static void fa_scan_block_1q_scale(const float *qp, const uint32_t *k_u32, const uint32_t *v_u32,
                                                     uint32_t nt, float scale, FaPartial &st) {
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        const uint32_t *kp = k_u32 + ti * 64u;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (uint32_t d = 0u; d < 64u; d += 2u) {
            const uint32_t kw0 = kp[d];
            const uint32_t kw1 = kp[d + 1u];
            const float *q4 = qp + d * 2u;
            d0 += q4[0] * gl_rv::bits_f32(kw0 << 16);
            d1 += q4[1] * gl_rv::bits_f32(kw0 & 0xFFFF0000u);
            d2 += q4[2] * gl_rv::bits_f32(kw1 << 16);
            d3 += q4[3] * gl_rv::bits_f32(kw1 & 0xFFFF0000u);
        }
        const float sc = ((d0 + d1) + (d2 + d3)) * scale;
        const uint32_t *vp = v_u32 + ti * 64u;
        float *op = st.o;
        if (st.l == 0.0f) {
            st.m = sc;
            st.l = 1.0f;
            auto *ou = (uint32_t *)op;
            for (uint32_t d = 0u; d < 64u; d += 2u) {
                const uint32_t vw0 = vp[d];
                const uint32_t vw1 = vp[d + 1u];
                uint32_t *o4 = ou + d * 2u;
                o4[0] = vw0 << 16;
                o4[1] = vw0 & 0xFFFF0000u;
                o4[2] = vw1 << 16;
                o4[3] = vw1 & 0xFFFF0000u;
            }
        } else if (sc > st.m) {
            const float alpha = gl_rv::fast_expf(st.m - sc);
            st.l = st.l * alpha + 1.0f;
            for (uint32_t d = 0u; d < 64u; d += 2u) {
                const uint32_t vw0 = vp[d];
                const uint32_t vw1 = vp[d + 1u];
                float *o4 = op + d * 2u;
                o4[0] = o4[0] * alpha + gl_rv::bits_f32(vw0 << 16);
                o4[1] = o4[1] * alpha + gl_rv::bits_f32(vw0 & 0xFFFF0000u);
                o4[2] = o4[2] * alpha + gl_rv::bits_f32(vw1 << 16);
                o4[3] = o4[3] * alpha + gl_rv::bits_f32(vw1 & 0xFFFF0000u);
            }
            st.m = sc;
        } else {
            const float w = gl_rv::fast_expf(sc - st.m);
            st.l += w;
            for (uint32_t d = 0u; d < 64u; d += 2u) {
                const uint32_t vw0 = vp[d];
                const uint32_t vw1 = vp[d + 1u];
                float *o4 = op + d * 2u;
                o4[0] += w * gl_rv::bits_f32(vw0 << 16);
                o4[1] += w * gl_rv::bits_f32(vw0 & 0xFFFF0000u);
                o4[2] += w * gl_rv::bits_f32(vw1 << 16);
                o4[3] += w * gl_rv::bits_f32(vw1 & 0xFFFF0000u);
            }
        }
    }
}

static inline void fa_scan_block_1q(const float *qp, const uint32_t *k_u32, const uint32_t *v_u32,
                                    uint32_t nt, FaPartial &st) {
    fa_scan_block_1q_scale(qp, k_u32, v_u32, nt, kAttnScale, st);
}

// Integer-only IEEE Round-to-Nearest-Even BF16[16] -> BFP8 (1 exp byte + 16 signed-mag bytes).
// Zero fdiv/fsqrt/soft-float (Blackhole Hard Law #2)!
static inline void pack_bfp8_row16_bf16(const uint16_t *row, uint8_t &out_exp, uint8_t *out16) {
    uint32_t max_exp = 0u;
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint32_t e = (uint32_t(row[j]) >> 7u) & 0xFFu;
        if (e > max_exp) max_exp = e;
    }
    out_exp = uint8_t(max_exp);
    auto *d32 = (uint32_t *)out16;
    if (max_exp == 0u) {
        d32[0] = 0u; d32[1] = 0u; d32[2] = 0u; d32[3] = 0u;
        return;
    }
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint32_t u = uint32_t(row[j]);
        const uint32_t e = (u >> 7u) & 0xFFu;
        uint8_t b = 0u;
        if (e != 0u) {
            const uint32_t diff = max_exp - e;
            if (diff < 8u) {
                const uint32_t sign = u >> 15u;
                const uint32_t sig = 0x80u | (u & 0x7Fu);
                const uint32_t shift = 1u + diff;
                const uint32_t half = 1u << (shift - 1u);
                const uint32_t lsb = (sig >> shift) & 1u;
                const uint32_t q = (sig + (half - 1u) + lsb) >> shift;
                const uint32_t mag = (q > 127u) ? 127u : q;
                if (mag != 0u) b = uint8_t((sign << 7u) | mag);
            }
        }
        out16[j] = b;
    }
}

// Single-token All-BFP8 pre-tiled KV write to DRAM (8,704 B/head for both SWA and Global):
//   K_tiled[ks=0..3]: [exp: 8*16=128 B][dat: 8*256 B] -> stride 2,176 B
//   V_tiled[ds=0..7]: [exp: 4*16= 64 B][dat: 4*256 B] -> stride 1,088 B
// Uses `scratch_l1` (1,664 B; caller passes GL_KV_SCRATCH_ADDR + 512u).
[[gnu::noinline, gnu::optimize("Os")]] static void kv_write_tiled_1tok(uint32_t src_noc0, uint32_t dst_noc1,
                                                                       uint32_t blk_base, uint32_t hk,
                                                                       uint32_t tok_in_blk, uint32_t k_bf16_l1,
                                                                       uint32_t v_bf16_l1, uint32_t /*is_global*/,
                                                                       uint32_t scratch_l1) {
    const uint32_t ks = tok_in_blk >> 4;
    const uint32_t kr = tok_in_blk & 15u;
    const auto *kb = (const uint16_t *)k_bf16_l1;
    const auto *vb = (const uint16_t *)v_bf16_l1;

    // Blackhole GDDR6 requires src%64 == dst%64 on DRAM R/W: stride v_exp/k_dat/v_dat by 64B!
    const uint32_t k_strip_dram = blk_base + hk * GL_KV_HEAD_BYTES + ks * 2176u;
    const uint32_t v_head_dram = blk_base + (2u + hk) * GL_KV_HEAD_BYTES;
    const uint32_t k_exp_l1 = scratch_l1 + 0x000u; // 128 B (64B aligned)
    const uint32_t k_dat_l1 = scratch_l1 + 0x080u; // 512 B: [d][64B], row placed at +((kr*16)&63)
    const uint32_t v_exp_l1 = scratch_l1 + 0x280u; // 512 B: [d][64B], row placed at +ks*16
    const uint32_t v_dat_l1 = scratch_l1 + 0x480u; // 512 B: [d][64B], row placed at +((kr*16)&63)
    const uint32_t kr_al64 = (kr & 3u) * 16u;
    const uint32_t ks_al64 = ks * 16u;

    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    noc0_read_raw(src_noc0, k_strip_dram, k_exp_l1, 128u, 8u, 0u);
    ++rd_issued;
    for (uint32_t d = 0u; d < 8u; ++d) {
        while ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 5u) {
        }
        noc0_read_raw(src_noc0, v_head_dram + d * 1088u + ks_al64, v_exp_l1 + d * 64u + ks_al64, 16u, 8u, 0u);
        ++rd_issued;
    }
    uint8_t ke[8], ve[8];
    for (uint32_t d = 0u; d < 8u; ++d) {
        pack_bfp8_row16_bf16(kb + d * 16u, ke[d], (uint8_t *)(k_dat_l1 + d * 64u + kr_al64));
        pack_bfp8_row16_bf16(vb + d * 16u, ve[d], (uint8_t *)(v_dat_l1 + d * 64u + kr_al64));
    }
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
    }
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 8u)) {
    }
    FENCE();
    auto *ke_buf = (uint8_t *)k_exp_l1;
    for (uint32_t d = 0u; d < 8u; ++d) {
        ke_buf[d * 16u + kr] = ke[d];
        ((uint8_t *)(v_exp_l1 + d * 64u + ks_al64))[kr] = ve[d];
    }
    FENCE();
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    noc1_write_nb(dst_noc1, k_strip_dram, k_exp_l1, 128u, wr_issued, hk);
    for (uint32_t d = 0u; d < 8u; ++d) {
        noc1_write_nb(dst_noc1, k_strip_dram + 128u + d * 256u + kr * 16u, k_dat_l1 + d * 64u + kr_al64, 16u,
                      wr_issued, hk);
        noc1_write_nb(dst_noc1, v_head_dram + d * 1088u + ks_al64, v_exp_l1 + d * 64u + ks_al64, 16u, wr_issued,
                      hk);
        noc1_write_nb(dst_noc1, v_head_dram + d * 1088u + 64u + (ks * 16u + kr) * 16u,
                      v_dat_l1 + d * 64u + kr_al64, 16u, wr_issued, hk);
    }
    noc1_wait_writes(wr_issued);
}

// Fast pre-packed batch KV write: `pre_l1` has `n_tok` entries at stride 320 B:
//   [0..7]: ke[8], [8..15]: ve[8], [16..143]: k_dat[8][16], [144..271]: v_dat[8][16]
[[gnu::noinline, gnu::optimize("Os")]] static void kv_write_tiled_run_pre(uint32_t src_noc0, uint32_t dst_noc1,
                                                                          uint32_t blk_base, uint32_t hk, uint32_t ks,
                                                                          uint32_t kr0, uint32_t n_tok,
                                                                          uint32_t pre_l1, uint32_t scratch_l1) {
    const uint32_t k_strip_dram = blk_base + hk * GL_KV_HEAD_BYTES + ks * 2176u;
    const uint32_t v_head_dram = blk_base + (2u + hk) * GL_KV_HEAD_BYTES;
    const uint32_t k_exp_l1 = scratch_l1 + 0x0000u; // 128 B (64B aligned)
    const uint32_t v_exp_l1 = scratch_l1 + 0x0080u; // 512 B: [d=0..7][64B], exp placed at +ks*16
    const uint32_t k_dat_l1 = scratch_l1 + 0x0280u; // 2,048 B: [d=0..7][256B]
    const uint32_t v_dat_l1 = scratch_l1 + 0x0A80u; // 2,048 B: [d=0..7][256B]
    const uint32_t ks_al64 = ks * 16u;

    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    noc0_read_raw(src_noc0, k_strip_dram, k_exp_l1, 128u, 8u, 0u);
    ++rd_issued;
    for (uint32_t d = 0u; d < 8u; ++d) {
        while ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 5u) {
        }
        noc0_read_raw(src_noc0, v_head_dram + d * 1088u + ks_al64, v_exp_l1 + d * 64u + ks_al64, 16u, 8u, 0u);
        ++rd_issued;
    }

    for (uint32_t t = 0u; t < n_tok; ++t) {
        const uint32_t kr = kr0 + t;
        const auto *kd_src = (const uint32_t *)(pre_l1 + t * 320u + 16u);
        const auto *vd_src = (const uint32_t *)(pre_l1 + t * 320u + 144u);
        for (uint32_t d = 0u; d < 8u; ++d) {
            auto *kd_dst = (uint32_t *)(k_dat_l1 + d * 256u + kr * 16u);
            auto *vd_dst = (uint32_t *)(v_dat_l1 + d * 256u + kr * 16u);
            kd_dst[0] = kd_src[d * 4u + 0u]; kd_dst[1] = kd_src[d * 4u + 1u];
            kd_dst[2] = kd_src[d * 4u + 2u]; kd_dst[3] = kd_src[d * 4u + 3u];
            vd_dst[0] = vd_src[d * 4u + 0u]; vd_dst[1] = vd_src[d * 4u + 1u];
            vd_dst[2] = vd_src[d * 4u + 2u]; vd_dst[3] = vd_src[d * 4u + 3u];
        }
    }
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
    }
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0 || !noc_id_idle(kNoc0, 8u)) {
    }
    FENCE();

    auto *ke_buf = (uint8_t *)k_exp_l1;
    for (uint32_t t = 0u; t < n_tok; ++t) {
        const uint32_t kr = kr0 + t;
        const auto *ke = (const uint8_t *)(pre_l1 + t * 320u + 0u);
        const auto *ve = (const uint8_t *)(pre_l1 + t * 320u + 8u);
        for (uint32_t d = 0u; d < 8u; ++d) {
            ke_buf[d * 16u + kr] = ke[d];
            ((uint8_t *)(v_exp_l1 + d * 64u + ks_al64))[kr] = ve[d];
        }
    }
    FENCE();

    const uint32_t run_bytes = n_tok * 16u;
    const uint32_t kr0_off = kr0 * 16u;
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    noc1_write_nb(dst_noc1, k_strip_dram, k_exp_l1, 128u, wr_issued, hk);
    for (uint32_t d = 0u; d < 8u; ++d) {
        noc1_write_nb(dst_noc1, k_strip_dram + 128u + d * 256u + kr0_off, k_dat_l1 + d * 256u + kr0_off, run_bytes,
                      wr_issued, hk);
        noc1_write_nb(dst_noc1, v_head_dram + d * 1088u + ks_al64, v_exp_l1 + d * 64u + ks_al64, 16u, wr_issued, hk);
        noc1_write_nb(dst_noc1, v_head_dram + d * 1088u + 64u + ks * 256u + kr0_off, v_dat_l1 + d * 256u + kr0_off,
                      run_bytes, wr_issued, hk);
    }
    noc1_wait_writes(wr_issued);
}

// Zero unpopulated tail rows [nt .. 63] in All-BFP8 pre-tiled K_tiled (last strip) and V_tiled (NaN-safe!).
static inline void zero_tiled_kv_tail(uint32_t k_tiled_l1, uint32_t v_tiled_l1, uint32_t nt, uint32_t /*is_global*/) {
    if (nt >= 64u) return;
    const uint32_t ks_last = (nt - 1u) >> 4;
    const uint32_t rem = nt & 15u;
    const uint32_t ks_zero = (nt + 15u) >> 4;

    if (rem != 0u) {
        const uint32_t kb = k_tiled_l1 + ks_last * 2176u;
        auto *ke = (uint8_t *)kb;
        auto *kd = (uint32_t *)(kb + 128u);
        const uint32_t nw = (16u - rem) * 4u;
        for (uint32_t dt = 0u; dt < 8u; ++dt) {
            for (uint32_t r = rem; r < 16u; ++r) ke[dt * 16u + r] = 0u;
            uint32_t *dst = kd + dt * 64u + rem * 4u;
            for (uint32_t i = 0u; i < nw; ++i) dst[i] = 0u;
        }
    }
    for (uint32_t ds = 0u; ds < 8u; ++ds) {
        const uint32_t vb = v_tiled_l1 + ds * 1088u;
        auto *ve = (uint8_t *)vb;
        auto *vd = (uint32_t *)(vb + 64u);
        if (rem != 0u) {
            for (uint32_t r = rem; r < 16u; ++r) ve[ks_last * 16u + r] = 0u;
            uint32_t *dst = vd + ks_last * 64u + rem * 4u;
            const uint32_t nw = (16u - rem) * 4u;
            for (uint32_t i = 0u; i < nw; ++i) dst[i] = 0u;
        }
        for (uint32_t ks = ks_zero; ks < 4u; ++ks) {
            auto *ve32 = (uint32_t *)(vb + ks * 16u);
            ve32[0] = 0u; ve32[1] = 0u; ve32[2] = 0u; ve32[3] = 0u;
            uint32_t *dst = vd + ks * 64u;
            for (uint32_t i = 0u; i < 64u; ++i) dst[i] = 0u;
        }
    }
    FENCE();
}

// ZERO-PACKING Tensix FPU + SFPU FlashAttention on compressed BFP8/BFP4 pre-tiled K_tiled/V_tiled!
[[gnu::noinline, gnu::noclone]] static void fa_scan_block_fpu_tiled(uint32_t q_tiled_l1, uint32_t k_tiled_l1,
                                                                           uint32_t v_tiled_l1, uint32_t nt,
                                                                           uint32_t cur_pos, uint32_t m_rows,
                                                                           uint32_t is_global, float scale,
                                                                           const uint32_t *r_win_lo,
                                                                           const uint32_t *r_win_hi, uint32_t o_acc_l1,
                                                                           FaPartial *sts) {
    constexpr uint32_t kPTiledL1 = GL_LOCAL_OUT_ADDR + 0x0800u; //  1 KiB
    constexpr uint32_t kOutMatL1 = GL_LOCAL_OUT_ADDR + 0x1000u; //  4 KiB
    constexpr uint32_t kBcastL1  = GL_LOCAL_OUT_ADDR + 0x2000u; // 512 B
    constexpr uint32_t kLblkL1   = GL_LOCAL_OUT_ADDR + 0x2800u; // 512 B

    const uint32_t n_kstrips = (nt + 15u) >> 4; // 1..4
    if (nt < 64u) {
        zero_tiled_kv_tail(k_tiled_l1, v_tiled_l1, nt, is_global);
    }

    // 1. Direct Tensix FPU S = Q[8, 128] @ K_tiled^T (All-BFP8 HiFi2)
    run_local_bf16_matmul(k_tiled_l1, q_tiled_l1, kOutMatL1, n_kstrips, 8u, 2176u, GL_WFMT_BFP8);

    // 2. Mask invalid entries + 1-cycle integer row-max -> ONE 32-lane SFPU GL_VEC_FA_SOFTMAX_BF16!
    constexpr uint32_t kNegBigBits = 0xD01502F9u;
    constexpr uint32_t kPosBigBits = 0x501502F9u;
    auto *s_u32 = (uint32_t *)kOutMatL1;
    auto *mb_u32 = (uint32_t *)kBcastL1;
    auto *p_u32 = (uint32_t *)kPTiledL1;
    if (n_kstrips < 4u) {
        for (uint32_t i = n_kstrips * 64u; i < 256u; ++i) p_u32[i] = 0u;
    }

    float row_alpha[GL_MAX_M];
    bool any_valid = false;
    for (uint32_t r = 0u; r < 8u; ++r) {
        uint32_t t_lo = 0u, t_hi = 0u;
        if (r < m_rows) {
            const uint32_t lo = (cur_pos > r_win_lo[r]) ? cur_pos : r_win_lo[r];
            const uint32_t hi = ((cur_pos + nt) < r_win_hi[r]) ? (cur_pos + nt) : r_win_hi[r];
            if (lo < hi) {
                t_lo = lo - cur_pos;
                t_hi = hi - cur_pos;
            }
        }
        uint32_t m_bits = kPosBigBits;
        if (t_lo >= t_hi) {
            row_alpha[r] = 1.0f;
            for (uint32_t ks = 0u; ks < n_kstrips; ++ks) {
                uint32_t *sr = s_u32 + (ks * 8u + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) sr[k] = kNegBigBits;
            }
        } else {
            any_valid = true;
            int32_t best_ord = -0x7FFFFFFF;
            uint32_t best_u = kNegBigBits;
            for (uint32_t ks = 0u; ks < n_kstrips; ++ks) {
                const uint32_t t0 = ks * 16u;
                uint32_t *sr = s_u32 + (ks * 8u + r) * 16u;
                if (t0 >= t_lo && (t0 + 16u) <= t_hi) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t u = sr[k];
                        const int32_t o = f32_ord_bits(u);
                        if (o > best_ord) { best_ord = o; best_u = u; }
                    }
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t t = t0 + k;
                        if (t < t_lo || t >= t_hi) {
                            sr[k] = kNegBigBits;
                        } else {
                            const uint32_t u = sr[k];
                            const int32_t o = f32_ord_bits(u);
                            if (o > best_ord) { best_ord = o; best_u = u; }
                        }
                    }
                }
            }
            const float m_blk = gl_rv::bits_f32(best_u) * scale;
            const float m_new = (m_blk > sts[r].m) ? m_blk : sts[r].m;
            row_alpha[r] = (sts[r].l > 0.0f) ? gl_rv::fast_expf(sts[r].m - m_new) : 0.0f;
            sts[r].m = m_new;
            m_bits = gl_rv::f32_bits(m_new);
        }
        uint32_t *md = mb_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) md[k] = m_bits;
    }
    if (!any_valid) return;
    FENCE();

    run_local_vec(GL_VEC_FA_SOFTMAX_BF16, n_kstrips, 8u, kOutMatL1, kBcastL1, kPTiledL1,
                  kLblkL1, gl_rv::f32_bits(scale), 0u);
    const auto *lb_f32 = (const float *)kLblkL1;
    for (uint32_t r = 0u; r < 8u; ++r) {
        if (r < m_rows) {
            sts[r].l = sts[r].l * row_alpha[r] + lb_f32[r * 16u];
        }
        const uint32_t ab = gl_rv::f32_bits(row_alpha[r]);
        uint32_t *ad = mb_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) ad[k] = ab;
    }
    FENCE();

    // 3. Direct Tensix FPU O_blk = P[8, 64] @ V_tiled (All-BFP8_NT HiFi2)
    run_local_bf16_matmul(v_tiled_l1, kPTiledL1, kOutMatL1, 8u, 4u, 1088u, GL_WFMT_BFP8_NT);

    // 4. ONE 32-lane SFPU call: O_acc = O_acc * alpha + O_blk (ZERO soft-float!)
    run_local_vec(GL_VEC_O_ACCUM_F32, 8u, 8u, o_acc_l1, kOutMatL1, o_acc_l1, 0u, kBcastL1, 0u);
}

// Pack Q[m_rows][128] FP32 into [8 k_tiles][8 rows][16] BF16 (2 KiB) for Tensix FPU FlashAttention!
static inline void fa_pack_q_tiled_bf16(const float *qbase, uint32_t m_rows, uint32_t dst_l1) {
    auto *dst = (uint16_t *)dst_l1;
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        for (uint32_t r = 0u; r < 8u; ++r) {
            uint16_t *td = dst + (kt * 8u + r) * 16u;
            if (r < m_rows) {
                const float *qp = qbase + r * GL_HEAD_DIM + kt * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) td[k] = gl_rv::f32_to_bf16(qp[k]);
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) td[k] = 0u;
            }
        }
    }
    FENCE();
}

// Tensix FPU + SFPU FlashAttention over a block of `nt` (1..64) row-major BF16 K/V rows for `m_rows` (1..8) queries!
// Overlaps BRISC Pack-V with Tensix FPU Q@K^T!
[[gnu::noinline, gnu::noclone]] static void fa_scan_block_fpu(uint32_t q_tiled_l1, const uint32_t *k_u32,
                                                                     const uint32_t *v_u32, uint32_t nt,
                                                                     uint32_t cur_pos, uint32_t m_rows, float scale,
                                                                     const uint32_t *r_win_lo, const uint32_t *r_win_hi,
                                                                     FaPartial *sts) {
    constexpr uint32_t kKTiledL1 = GL_LOCAL_OUT_ADDR + 0x0000u; // 16 KiB
    constexpr uint32_t kPTiledL1 = GL_LOCAL_OUT_ADDR + 0x4800u; //  1 KiB
    constexpr uint32_t kOutMatL1 = GL_LOCAL_OUT_ADDR + 0x5000u; //  4 KiB
    constexpr uint32_t kBcastL1  = GL_LOCAL_OUT_ADDR + 0x7000u; // 512 B
    constexpr uint32_t kLblkL1   = GL_LOCAL_OUT_ADDR + 0x7800u; // 512 B
    constexpr uint32_t kVTiledL1 = GL_LOCAL_OUT_ADDR + 0x8000u; // 16 KiB (overlapped with Q@K^T!)

    const uint32_t n_kstrips = (nt + 15u) >> 4; // 1..4
    auto *kt_u32 = (uint32_t *)kKTiledL1;

    // 1. Pack K[nt, 128] row-major BF16 -> [n_kstrips][8 k_tiles][16 keys][16 d] BF16
    if (nt == 64u) {
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            const uint32_t *src_ks = k_u32 + ks * (16u * 64u);
            uint32_t *strip_dst = kt_u32 + ks * (8u * 128u);
            for (uint32_t kr = 0u; kr < 16u; ++kr) {
                const uint32_t *src = src_ks + kr * 64u;
                uint32_t *td = strip_dst + kr * 8u;
                for (uint32_t dt = 0u; dt < 8u; ++dt) {
                    const uint32_t *sd = src + dt * 8u;
                    td[0] = sd[0]; td[1] = sd[1]; td[2] = sd[2]; td[3] = sd[3];
                    td[4] = sd[4]; td[5] = sd[5]; td[6] = sd[6]; td[7] = sd[7];
                    td += 128u;
                }
            }
        }
    } else {
        for (uint32_t ks = 0u; ks < n_kstrips; ++ks) {
            const uint32_t t_base = ks * 16u;
            uint32_t *strip_dst = kt_u32 + ks * (8u * 128u);
            for (uint32_t kr = 0u; kr < 16u; ++kr) {
                const uint32_t t = t_base + kr;
                uint32_t *td = strip_dst + kr * 8u;
                if (t < nt) {
                    const uint32_t *src = k_u32 + t * 64u;
                    for (uint32_t dt = 0u; dt < 8u; ++dt) {
                        const uint32_t *sd = src + dt * 8u;
                        td[0] = sd[0]; td[1] = sd[1]; td[2] = sd[2]; td[3] = sd[3];
                        td[4] = sd[4]; td[5] = sd[5]; td[6] = sd[6]; td[7] = sd[7];
                        td += 128u;
                    }
                } else {
                    for (uint32_t dt = 0u; dt < 8u; ++dt) {
                        td[0] = 0u; td[1] = 0u; td[2] = 0u; td[3] = 0u;
                        td[4] = 0u; td[5] = 0u; td[6] = 0u; td[7] = 0u;
                        td += 128u;
                    }
                }
            }
        }
    }
    FENCE();

    // 2. Async launch Tensix FPU S = Q[8, 128] @ K^T, OVERLAP BRISC Pack-V into kVTiledL1!
    const uint32_t qk_seq = launch_local_bf16_matmul(kKTiledL1, q_tiled_l1, kOutMatL1, n_kstrips, 8u, 8u * 512u,
                                                     GL_WFMT_BF16_T);

    auto *vt_u32 = (uint32_t *)kVTiledL1;
    if (nt == 64u) {
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            const uint32_t *src_kt = v_u32 + kt * (16u * 64u);
            for (uint32_t kr = 0u; kr < 16u; ++kr) {
                const uint32_t *src = src_kt + kr * 64u;
                uint32_t *td = vt_u32 + kt * 128u + kr * 8u;
                for (uint32_t ds = 0u; ds < 8u; ++ds) {
                    const uint32_t *sd = src + ds * 8u;
                    td[0] = sd[0]; td[1] = sd[1]; td[2] = sd[2]; td[3] = sd[3];
                    td[4] = sd[4]; td[5] = sd[5]; td[6] = sd[6]; td[7] = sd[7];
                    td += 512u;
                }
            }
        }
    } else {
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            const uint32_t t_base = kt * 16u;
            for (uint32_t kr = 0u; kr < 16u; ++kr) {
                const uint32_t t = t_base + kr;
                uint32_t *td = vt_u32 + kt * 128u + kr * 8u;
                if (t < nt) {
                    const uint32_t *src = v_u32 + t * 64u;
                    for (uint32_t ds = 0u; ds < 8u; ++ds) {
                        const uint32_t *sd = src + ds * 8u;
                        td[0] = sd[0]; td[1] = sd[1]; td[2] = sd[2]; td[3] = sd[3];
                        td[4] = sd[4]; td[5] = sd[5]; td[6] = sd[6]; td[7] = sd[7];
                        td += 512u;
                    }
                } else {
                    for (uint32_t ds = 0u; ds < 8u; ++ds) {
                        td[0] = 0u; td[1] = 0u; td[2] = 0u; td[3] = 0u;
                        td[4] = 0u; td[5] = 0u; td[6] = 0u; td[7] = 0u;
                        td += 512u;
                    }
                }
            }
        }
    }
    wait_local_workers(qk_seq);

    // 3. Mask invalid entries + 1-cycle integer row-max -> ONE 32-lane SFPU GL_VEC_FA_SOFTMAX_BF16!
    constexpr uint32_t kNegBigBits = 0xD01502F9u; // -1e10f
    constexpr uint32_t kPosBigBits = 0x501502F9u; // +1e10f
    auto *s_u32 = (uint32_t *)kOutMatL1;
    auto *mb_u32 = (uint32_t *)kBcastL1;
    auto *p_u32 = (uint32_t *)kPTiledL1;
    if (n_kstrips < 4u) {
        for (uint32_t i = n_kstrips * 64u; i < 256u; ++i) p_u32[i] = 0u;
    }

    float row_alpha[GL_MAX_M];
    bool any_valid = false;
    for (uint32_t r = 0u; r < 8u; ++r) {
        uint32_t t_lo = 0u, t_hi = 0u;
        if (r < m_rows) {
            const uint32_t lo = (cur_pos > r_win_lo[r]) ? cur_pos : r_win_lo[r];
            const uint32_t hi = ((cur_pos + nt) < r_win_hi[r]) ? (cur_pos + nt) : r_win_hi[r];
            if (lo < hi) {
                t_lo = lo - cur_pos;
                t_hi = hi - cur_pos;
            }
        }
        uint32_t m_bits = kPosBigBits;
        if (t_lo >= t_hi) {
            row_alpha[r] = 1.0f;
            for (uint32_t ks = 0u; ks < n_kstrips; ++ks) {
                uint32_t *sr = s_u32 + (ks * 8u + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) sr[k] = kNegBigBits;
            }
        } else {
            any_valid = true;
            int32_t best_ord = -0x7FFFFFFF;
            uint32_t best_u = kNegBigBits;
            for (uint32_t ks = 0u; ks < n_kstrips; ++ks) {
                const uint32_t t0 = ks * 16u;
                uint32_t *sr = s_u32 + (ks * 8u + r) * 16u;
                if (t0 >= t_lo && (t0 + 16u) <= t_hi) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t u = sr[k];
                        const int32_t o = f32_ord_bits(u);
                        if (o > best_ord) { best_ord = o; best_u = u; }
                    }
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t t = t0 + k;
                        if (t < t_lo || t >= t_hi) {
                            sr[k] = kNegBigBits;
                        } else {
                            const uint32_t u = sr[k];
                            const int32_t o = f32_ord_bits(u);
                            if (o > best_ord) { best_ord = o; best_u = u; }
                        }
                    }
                }
            }
            const float m_blk = gl_rv::bits_f32(best_u) * scale;
            const float m_new = (m_blk > sts[r].m) ? m_blk : sts[r].m;
            row_alpha[r] = (sts[r].l > 0.0f) ? gl_rv::fast_expf(sts[r].m - m_new) : 0.0f;
            sts[r].m = m_new;
            m_bits = gl_rv::f32_bits(m_new);
        }
        uint32_t *md = mb_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) md[k] = m_bits;
    }
    if (!any_valid) {
        return;
    }
    FENCE();
    run_local_vec(GL_VEC_FA_SOFTMAX_BF16, n_kstrips, 8u, kOutMatL1, kBcastL1, kPTiledL1,
                  kLblkL1, gl_rv::f32_bits(scale), 0u);
    const auto *lb_f32 = (const float *)kLblkL1;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        sts[r].l = sts[r].l * row_alpha[r] + lb_f32[r * 16u];
    }

    // 4. Tensix FPU: O_blk = P[8, 64] @ V[64, 128] (V already packed during Q@K^T!)
    run_local_bf16_matmul(kVTiledL1, kPTiledL1, kOutMatL1, 8u, 4u, 4u * 512u, GL_WFMT_BF16_NT);

    // 5. Rescale & accumulate O_blk into sts[r].o ONCE per 64-token block!
    const auto *o_f32 = (const float *)kOutMatL1;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const float alpha = row_alpha[r];
        float *op = sts[r].o;
        if (alpha == 0.0f) {
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                const auto *ob = (const uint32_t *)(o_f32 + (ds * 8u + r) * 16u);
                auto *od = (uint32_t *)(op + ds * 16u);
                for (uint32_t k = 0u; k < 16u; ++k) od[k] = ob[k];
            }
        } else {
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                const float *ob = o_f32 + (ds * 8u + r) * 16u;
                float *od = op + ds * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    od[k] = od[k] * alpha + ob[k];
                }
            }
        }
    }
}

[[gnu::noinline]] static void run_attention(const volatile GlLayerDesc &L, uint32_t m_rows, uint32_t R, const uint16_t *cached_pt,
                          uint32_t cached_pt_stride_u16) {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDecCmd &cmd = cmd_rw();
    const uint32_t out_stride = R * 64u;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;

    constexpr uint32_t kRaw0L1 = GL_W_RING_ADDR + 0x00000u;
    constexpr uint32_t kRaw1L1 = GL_W_RING_ADDR + 0x02000u;
    constexpr uint32_t kQHeadL1 = GL_W_RING_ADDR + 0x04000u;
    constexpr uint32_t kGateHeadL1 = GL_W_RING_ADDR + 0x06000u;
    constexpr uint32_t kPtL1 = GL_W_RING_ADDR + 0x08000u;
    constexpr uint32_t kFaRecvL1 = GL_W_RING_ADDR + 0x10000u;

    const bool causal_pf = (cmd.flags & 16u) != 0u;
    const bool kv_split16 = (m_rows > 1u);
    bool causal_1split = false;
    if (causal_pf && m_rows > 1u) {
        const uint32_t min_seq = cmd.seq_len[0];
        const uint32_t max_seq = cmd.seq_len[m_rows - 1u];
        const uint32_t min_ws = (L.is_global != 0u || min_seq <= GL_SWA_WINDOW) ? 0u : (min_seq - GL_SWA_WINDOW);
        const uint32_t n_blk_c = ((max_seq + 63u) >> 6) - (min_ws >> 6);
        causal_1split = (n_blk_c <= 4u);
    }
    const bool q_split96 = causal_pf && (m_rows > 1u);
    // Fast direct GQA-8 zero-merge path for B=8 (!causal_pf) when every slot has <= 1 KV block (seq_len <= 64):
    // scatters Q & Gate directly to the 32 GQA-8 owner cores (eliminates 2 sync_chip + 3 scatter hops + scalar merge!).
    bool fast_b8_1blk = (!causal_pf && m_rows == 8u);
    if (fast_b8_1blk) {
        for (uint32_t r = 0u; r < 8u; ++r) {
            if (cmd.seq_len[r] > 64u) {
                fast_b8_1blk = false;
                break;
            }
        }
    }
    uint32_t q_rbeg[4]{0u, 0u, 0u, m_rows};
    if (q_split96) {
        q_rbeg[1] = (m_rows + 2u) / 3u;
        q_rbeg[2] = (2u * m_rows + 2u) / 3u;
    }

    // 1. Sync after qkvg MVMUL, then scatter strips directly to head-owner cores (0..31/95 Q/Gate, 96..111 or 32..33 K/V)!
    sync_chip();
    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(GL_QKVG_SPB, q0, q1);
    for (uint32_t i = 0u; i < (q1 - q0); ++i) {
        const uint32_t g = ch + 8u * (q0 + i);
        const uint32_t src_l1 = GL_LOCAL_OUT_ADDR + i * out_stride;
        if (g < 256u) {
            const uint32_t qh = g >> 3;
            if (fast_b8_1blk) {
                const uint32_t d_in = g & 7u;
                const uint32_t grp_off = qh >> 3;
                const uint32_t q_in = qh & 7u;
                for (uint32_t r = 0u; r < 8u; ++r) {
                    const uint32_t dst_c = r * 4u + grp_off;
                    noc0_write_nb(c.all_coords[dst_c], kRaw0L1 + q_in * 512u + d_in * 64u, src_l1 + r * 64u, 64u);
                }
            } else if (q_split96) {
                const uint32_t dst_strip = kRaw0L1 + (g & 7u) * out_stride;
                for (uint32_t p = 0u; p < 3u; ++p) {
                    const uint32_t rc = q_rbeg[p + 1u] - q_rbeg[p];
                    if (rc > 0u) {
                        const uint32_t roff = q_rbeg[p] * 64u;
                        noc0_write_nb(c.all_coords[qh + p * 32u], dst_strip + roff, src_l1 + roff, rc * 64u);
                    }
                }
            } else {
                noc0_write_nb(c.all_coords[qh], kRaw0L1 + (g & 7u) * out_stride, src_l1, out_stride);
            }
        } else if (g < 272u) {
            const uint32_t hk = (g - 256u) >> 3;
            if (kv_split16) {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    noc0_write_nb(c.all_coords[96u + hk * 8u + r], kRaw0L1 + (g & 7u) * 64u, src_l1 + r * 64u, 64u);
                }
            } else {
                noc0_write_nb(c.all_coords[32u + hk], kRaw0L1 + (g & 7u) * out_stride, src_l1, out_stride);
            }
        } else if (g < 288u) {
            const uint32_t hk = (g - 272u) >> 3;
            if (kv_split16) {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    noc0_write_nb(c.all_coords[96u + hk * 8u + r], kRaw1L1 + (g & 7u) * 64u, src_l1 + r * 64u, 64u);
                }
            } else {
                noc0_write_nb(c.all_coords[32u + hk], kRaw1L1 + (g & 7u) * out_stride, src_l1, out_stride);
            }
        } else {
            const uint32_t qh = (g - 288u) >> 3;
            if (fast_b8_1blk) {
                const uint32_t d_in = (g - 288u) & 7u;
                const uint32_t grp_off = qh >> 3;
                const uint32_t q_in = qh & 7u;
                for (uint32_t r = 0u; r < 8u; ++r) {
                    const uint32_t dst_c = r * 4u + grp_off;
                    noc0_write_nb(c.all_coords[dst_c], kGateHeadL1 + (d_in * 8u + q_in) * 64u, src_l1 + r * 64u, 64u);
                }
            } else {
                noc0_write_nb(c.all_coords[qh], kRaw1L1 + (g & 7u) * out_stride, src_l1, out_stride);
            }
        }
    }
    noc0_wait_writes();

    const uint16_t *pt = cached_pt;
    uint32_t pt_stride_u16 = cached_pt_stride_u16;
    if (pt == nullptr) {
        const uint32_t pt_rows = causal_pf ? 1u : m_rows;
        uint32_t max_blk_needed = 1u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t b = (cmd.seq_len[r] + 63u) >> 6;
            if (b > max_blk_needed) max_blk_needed = b;
        }
        const uint32_t pt_row_bytes = ((max_blk_needed * 2u) + 63u) & ~63u;
        if (rank == 0u) {
            for (uint32_t r = 0u; r < pt_rows; ++r) {
                noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PAGE_TABLE + r * 4096u,
                               kPtL1 + r * 4096u, pt_row_bytes);
            }
        }
        sync_chip();
        if (rank == 0u) {
            for (uint32_t r = 0u; r < pt_rows; ++r) {
                noc0_mcast_all(kPtL1 + r * 4096u, kPtL1 + r * 4096u, pt_row_bytes, false);
            }
        }
        pt = (const uint16_t *)kPtL1;
        pt_stride_u16 = 2048u;
    }
    if (kv_split16 && causal_pf && (rank == 96u || rank == 104u)) {
        auto *flg = (volatile uint32_t *)(GL_KV_SCRATCH_ADDR + 0x2800u);
        for (uint32_t r = 0u; r < 8u; ++r) flg[r * 4u] = 0u;
        FENCE();
    }
    sync_chip();

    // 2. Parallel QK-norm + RoPE + 16-Core Paged KV DRAM Write!
    auto unpack_head_strips = [&](uint32_t raw_base, uint32_t r, float *dst128) {
        for (uint32_t s = 0u; s < 8u; ++s) {
            const auto *sp = (const uint32_t *)(raw_base + s * out_stride) + r * 16u;
            auto *dp = (uint32_t *)dst128 + s * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dp[k] = sp[k];
        }
    };

    // Unified GQA-8 FlashDecoding layout for !causal_pf (B=1..8):
    //   8 Q heads sharing the same (slot r, kv_head hk) pack into ONE fa_scan_block_fpu(m_rows=8) call!
    //   8x less KV DRAM traffic, 8x less K/V packing, 100% FPU row utilization, 96..120 active cores!
    const bool use_32head_b1 = (!causal_pf && m_rows == 1u && cmd.seq_len[0] <= 64u);
    const uint32_t gqa_groups = m_rows * 4u;
    uint32_t gqa_splits = c.num_cores / gqa_groups;
    if (gqa_splits > 24u) gqa_splits = 24u;
    auto eff_splits_for = [&](uint32_t r_idx) -> uint32_t {
        const uint32_t seq = cmd.seq_len[r_idx];
        const uint32_t ws = (L.is_global != 0u || seq <= GL_SWA_WINDOW) ? 0u : (seq - GL_SWA_WINDOW);
        if (seq <= ws) return 1u;
        const uint32_t nb_r = ((seq + 63u) >> 6) - (ws >> 6);
        uint32_t es = (nb_r < gqa_splits) ? nb_r : gqa_splits;
        return (es == 0u) ? 1u : es;
    };

    if (q_split96 && rank < 96u) {
        // 96-Core Parallel QK-Norm + RoPE for causal_pf (DFlash2 verify): <= 3 rows/core instead of 8!
        const uint32_t qh = rank & 31u;
        const uint32_t part = rank >> 5;
        const uint32_t rb = q_rbeg[part];
        const uint32_t re = q_rbeg[part + 1u];
        if (rank < GL_Q_HEADS && !causal_1split) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                float *gdst = (float *)kGateHeadL1 + r * GL_HEAD_DIM;
                unpack_head_strips(kRaw1L1, r, gdst);
            }
        }
        for (uint32_t r = rb; r < re; ++r) {
            float *qdst = (float *)kQHeadL1 + r * GL_HEAD_DIM;
            unpack_head_strips(kRaw0L1, r, qdst);
            qk_norm_and_rope_128(qdst, L.is_global, cmd.rope_cos[r], cmd.rope_sin[r]);
        }
        FENCE();
        const uint32_t rc = re - rb;
        if (rc > 0u) {
            const uint32_t off = rb * GL_HEAD_DIM * 4u;
            const uint32_t bytes = rc * GL_HEAD_DIM * 4u;
            if (causal_1split) {
                if (part != 0u) {
                    noc0_write_sync(c.all_coords[qh], kQHeadL1 + off, kQHeadL1 + off, bytes);
                }
            } else {
                for (uint32_t p = 0u; p < 3u; ++p) {
                    if (p != part) {
                        noc0_write_nb(c.all_coords[qh + p * 32u], kQHeadL1 + off, kQHeadL1 + off, bytes);
                    }
                }
                noc0_wait_writes();
            }
        }
    } else if (fast_b8_1blk && rank < 32u) {
        // 32 GQA-8 owner cores run QK-norm+RoPE OVERLAPPED with 16 KV-write cores (96..111)!
        const uint32_t r = rank >> 2;
        for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
            qk_norm_and_rope_128((float *)(kRaw0L1 + q_in * 512u), L.is_global, cmd.rope_cos[r], cmd.rope_sin[r]);
        }
        FENCE();
    } else if (!q_split96 && !fast_b8_1blk && rank < GL_Q_HEADS) {
        if (use_32head_b1) {
            // B=1, seq_len <= 64 (1 KV block): core `rank` (0..31) handles the whole block directly (no 3-way split/merge)!
            float *qdst = (float *)kQHeadL1;
            unpack_head_strips(kRaw0L1, 0u, qdst);
            qk_norm_and_rope_128(qdst, L.is_global, cmd.rope_cos[0], cmd.rope_sin[0]);
            float *gdst = (float *)kGateHeadL1;
            unpack_head_strips(kRaw1L1, 0u, gdst);
            FENCE();
        } else if (m_rows == 1u) {
            auto *qtmp = (float *)GL_QKV_L1_ADDR;
            unpack_head_strips(kRaw0L1, 0u, qtmp);
            qk_norm_and_rope_128(qtmp, L.is_global, cmd.rope_cos[0], cmd.rope_sin[0]);
            float *gdst = (float *)kGateHeadL1;
            unpack_head_strips(kRaw1L1, 0u, gdst);
            FENCE();
            const uint32_t grp = rank >> 3;
            const uint32_t q_in = rank & 7u;
            const uint32_t es = eff_splits_for(0u);
            for (uint32_t p = 0u; p < es; ++p) {
                noc0_write_nb(c.all_coords[grp * gqa_splits + p], kQHeadL1 + q_in * 512u, GL_QKV_L1_ADDR, 512u);
            }
            noc0_wait_writes();
        } else {
            // Batched B=2..8: unpack raw Q & Gate with pure u32 copies (ZERO soft-float here!),
            // scatter raw Q to 120 worker cores so ALL 120 cores do QK-norm+RoPE in parallel (<=3 rows/core)!
            const uint32_t nc = c.num_cores;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                float *qdst = (float *)GL_QKV_L1_ADDR + r * GL_HEAD_DIM;
                unpack_head_strips(kRaw0L1, r, qdst);
                float *gdst = (float *)kGateHeadL1 + r * GL_HEAD_DIM;
                unpack_head_strips(kRaw1L1, r, gdst);
            }
            FENCE();
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t t = r * GL_Q_HEADS + rank;
                const uint32_t dst_c = t % nc;
                const uint32_t slot = t / nc;
                noc0_write_nb(c.all_coords[dst_c], kFaRecvL1 + 0x8000u + slot * 512u,
                              GL_QKV_L1_ADDR + r * 512u, 512u);
            }
            noc0_wait_writes();
        }
    } else if (!kv_split16 && rank < GL_Q_HEADS + GL_KV_HEADS) {
        const uint32_t hk = rank - GL_Q_HEADS;
        if ((cmd.flags & 1u) != 0u) {
            auto *kv_tmp = (uint16_t *)GL_KV_SCRATCH_ADDR;
            auto *tmp_k = (float *)(GL_LOCAL_OUT_ADDR);
            auto *tmp_v = (float *)(GL_LOCAL_OUT_ADDR + 512u);
            const uint32_t pos = cmd.pos[0];
            const uint32_t lb = pos >> 6;
            const uint32_t tok_in_blk = pos & 63u;
            const uint32_t phys_blk = pt[lb];
            const uint32_t kv_bank = phys_blk & 7u;
            const uint32_t kv_local = phys_blk >> 3;
            const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
            const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];

            unpack_head_strips(kRaw0L1, 0u, tmp_k);
            qk_norm_and_rope_128(tmp_k, L.is_global, cmd.rope_cos[0], cmd.rope_sin[0]);
            unpack_head_strips(kRaw1L1, 0u, tmp_v);
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                kv_tmp[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                kv_tmp[128u + d] = gl_rv::f32_to_bf16(tmp_v[d]);
            }
            FENCE();
            kv_write_tiled_1tok(src_noc0, dst_noc1, blk_base, hk, tok_in_blk, GL_KV_SCRATCH_ADDR,
                                GL_KV_SCRATCH_ADDR + 256u, L.is_global, GL_KV_SCRATCH_ADDR + 512u);
        }
    } else if (kv_split16 && !causal_pf && rank >= 96u && rank < 112u && (cmd.flags & 1u) != 0u) {
        // 16-Core Pre-Tiled KV write (independent sequences B=2..8 -> disjoint physical blocks, zero RMW race!)
        const uint32_t hk = (rank - 96u) >> 3;
        const uint32_t r = (rank - 96u) & 7u;
        if (r < m_rows) {
            const uint32_t pos = cmd.pos[r];
            const uint32_t lb = pos >> 6;
            const uint32_t tok_in_blk = pos & 63u;
            const uint32_t phys_blk = pt[r * pt_stride_u16 + lb];
            const uint32_t kv_bank = phys_blk & 7u;
            const uint32_t kv_local = phys_blk >> 3;
            const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
            const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];

            auto *tmp_k = (float *)kRaw0L1;
            const auto *tmp_v = (const float *)kRaw1L1;
            qk_norm_and_rope_128(tmp_k, L.is_global, cmd.rope_cos[r], cmd.rope_sin[r]);
            auto *kv_tmp = (uint16_t *)GL_KV_SCRATCH_ADDR;
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                kv_tmp[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                kv_tmp[128u + d] = gl_rv::f32_to_bf16(tmp_v[d]);
            }
            FENCE();
            kv_write_tiled_1tok(src_noc0, dst_noc1, blk_base, hk, tok_in_blk, GL_KV_SCRATCH_ADDR,
                                GL_KV_SCRATCH_ADDR + 256u, L.is_global, GL_KV_SCRATCH_ADDR + 512u);
        }
    } else if (kv_split16 && causal_pf && rank >= 96u && rank < 112u && (cmd.flags & 1u) != 0u) {
        // 16-Core Parallel K-Norm/RoPE + BFP8 Pack (1 token/core -> 8x parallel!) -> 2-Core Batch DRAM RMW (0 extra sync!)
        const uint32_t hk = (rank - 96u) >> 3;
        const uint32_t r = (rank - 96u) & 7u;
        if (r < m_rows) {
            auto *tmp_k = (float *)kRaw0L1;
            const auto *tmp_v = (const float *)kRaw1L1;
            qk_norm_and_rope_128(tmp_k, L.is_global, cmd.rope_cos[r], cmd.rope_sin[r]);
            uint16_t k_bf16[GL_HEAD_DIM], v_bf16[GL_HEAD_DIM];
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                k_bf16[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                v_bf16[d] = gl_rv::f32_to_bf16(tmp_v[d]);
            }
            const uint32_t my_out = GL_KV_SCRATCH_ADDR + r * 320u;
            auto *ke = (uint8_t *)(my_out + 0u);
            auto *ve = (uint8_t *)(my_out + 8u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                pack_bfp8_row16_bf16(k_bf16 + d * 16u, ke[d], (uint8_t *)(my_out + 16u + d * 16u));
                pack_bfp8_row16_bf16(v_bf16 + d * 16u, ve[d], (uint8_t *)(my_out + 144u + d * 16u));
            }
            FENCE();
            if (r > 0u) {
                const uint32_t lead_kv = c.all_coords[96u + hk * 8u];
                noc0_write_nb(lead_kv, my_out, my_out, 272u);
                auto *one = (volatile uint32_t *)(GL_KV_SCRATCH_ADDR + 0x2800u + r * 16u);
                one[0] = 1u;
                FENCE();
                noc0_write_sync(lead_kv, GL_KV_SCRATCH_ADDR + 0x2800u + r * 16u,
                                GL_KV_SCRATCH_ADDR + 0x2800u + r * 16u, 16u);
            } else {
                for (uint32_t rr = 1u; rr < m_rows; ++rr) {
                    volatile uint32_t *fp = (volatile uint32_t *)(GL_KV_SCRATCH_ADDR + 0x2800u + rr * 16u);
                    while (*fp == 0u) {
                        FENCE();
                    }
                }
                FENCE();
                uint32_t r0 = 0u;
                while (r0 < m_rows) {
                    const uint32_t p0 = cmd.pos[r0];
                    const uint32_t lb = p0 >> 6;
                    const uint32_t ks = (p0 & 63u) >> 4;
                    const uint32_t kr0 = p0 & 15u;
                    uint32_t r1 = r0 + 1u;
                    while (r1 < m_rows && cmd.pos[r1] == p0 + (r1 - r0) && (cmd.pos[r1] >> 4) == (p0 >> 4)) {
                        ++r1;
                    }
                    const uint32_t phys_blk = pt[lb];
                    const uint32_t kv_bank = phys_blk & 7u;
                    const uint32_t kv_local = phys_blk >> 3;
                    const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                    kv_write_tiled_run_pre(c.dram_ch_noc0[kv_bank], c.dram_ch_noc1[kv_bank], blk_base, hk, ks, kr0,
                                           r1 - r0, GL_KV_SCRATCH_ADDR + r0 * 320u, GL_KV_SCRATCH_ADDR + 0x1000u);
                    r0 = r1;
                }
            }
        }
    }
    sync_chip();

    // 3. Massively Parallel FlashDecoding across 32..120 cores!
    if (fast_b8_1blk) {
        // Fast B=8 1-block GQA-8 path: 32 cores directly scan 1 KV block + fused GL_VEC_O_SCALE_GATED_BF16 -> Core 0!
        if (rank < 32u) {
            const uint32_t r = rank >> 2;
            const uint32_t hk = (rank >> 1) & 1u;
            const uint32_t hg = rank & 1u;
            const uint32_t seq = cmd.seq_len[r];
            auto *sts = (FaPartial *)GL_QKV_L1_ADDR;
            for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
                sts[q_in].m = -1e30f;
                sts[q_in].l = 0.0f;
            }
            constexpr uint32_t kQTiledL1 = GL_LOCAL_OUT_ADDR + 0x0000u;
            constexpr uint32_t kOutMatL1 = GL_LOCAL_OUT_ADDR + 0x1000u;
            constexpr uint32_t kBcastL1  = GL_LOCAL_OUT_ADDR + 0x2000u;
            constexpr uint32_t kOAccL1   = GL_LOCAL_OUT_ADDR + 0x3000u;
            constexpr uint32_t kKvBuf0L1 = GL_W_RING_ADDR + 0x20000u;
            fa_pack_q_tiled_bf16((const float *)kRaw0L1, 8u, kQTiledL1);
            auto *oa_u32 = (uint32_t *)kOAccL1;
            for (uint32_t i = 0u; i < 1024u; ++i) oa_u32[i] = 0u;
            if (seq > 0u) {
                const uint32_t phys_blk = pt[r * pt_stride_u16];
                const uint32_t kv_bank = phys_blk & 7u;
                const uint32_t kv_local = phys_blk >> 3;
                const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
                const uint32_t k_bytes = ((seq + 15u) >> 4) * 2176u;
                noc0_read_kv_pair_nb2(src_noc0, blk_base + hk * GL_KV_HEAD_BYTES,
                                      blk_base + (2u + hk) * GL_KV_HEAD_BYTES, kKvBuf0L1, kKvBuf0L1 + 16384u, k_bytes,
                                      GL_KV_HEAD_BYTES);
                noc0_wait_kv_pair();
                uint32_t r_win_lo[8], r_win_hi[8];
                for (uint32_t q_in = 0u; q_in < 8u; ++q_in) { r_win_lo[q_in] = 0u; r_win_hi[q_in] = seq; }
                fa_scan_block_fpu_tiled(kQTiledL1, kKvBuf0L1, kKvBuf0L1 + 16384u, seq, 0u, 8u, L.is_global, kAttnScale,
                                        r_win_lo, r_win_hi, kOAccL1, sts);
            }
            auto *il_u32 = (uint32_t *)kBcastL1;
            for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
                const float inv_l = (sts[q_in].l > 0.0f) ? gl_rv::fast_rcp(sts[q_in].l) : 0.0f;
                const uint32_t ub = gl_rv::f32_bits(inv_l);
                uint32_t *dst = il_u32 + q_in * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = ub;
            }
            FENCE();
            run_local_vec(GL_VEC_O_SCALE_GATED_BF16, 8u, 8u, kOAccL1, kGateHeadL1, kOutMatL1, 0u, kBcastL1, 0u);
            FENCE();
            const uint32_t qh_base = hk * 16u + hg * 8u;
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
                    const uint32_t strip = (qh_base + q_in) * 8u + ds;
                    noc0_write_nb(c.lead_noc0, GL_X_ACT_ADDR + strip * 256u + r * 32u,
                                  kOutMatL1 + (ds * 8u + q_in) * 32u, 32u);
                }
            }
            noc0_wait_writes();
        }
    } else if (use_32head_b1) {
        // Fast 1-block B=1 path (seq_len <= 64): 32 cores (0..31) scan the single KV block directly, ZERO split/merge,
        // and apply 32-lane HW SFPU GL_VEC_GATED_O_BF16 -> Core 0!
        if (rank < GL_Q_HEADS) {
            const uint32_t qh = rank;
            const uint32_t hk = qh >> 4;
            const uint32_t seq = cmd.seq_len[0];
            auto *sts = (FaPartial *)GL_QKV_L1_ADDR;
            sts[0].m = -1e30f;
            sts[0].l = 0.0f;
            constexpr uint32_t kQTiledL1 = GL_LOCAL_OUT_ADDR + 0x0000u;
            constexpr uint32_t kOAccL1   = GL_LOCAL_OUT_ADDR + 0x3000u;
            constexpr uint32_t kKvBuf0L1 = GL_W_RING_ADDR + 0x20000u;
            fa_pack_q_tiled_bf16((const float *)kQHeadL1, 1u, kQTiledL1);
            auto *oa_u32 = (uint32_t *)kOAccL1;
            for (uint32_t i = 0u; i < 1024u; ++i) oa_u32[i] = 0u;
            if (seq > 0u) {
                const uint32_t phys_blk = pt[0];
                const uint32_t kv_bank = phys_blk & 7u;
                const uint32_t kv_local = phys_blk >> 3;
                const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
                const uint32_t k_bytes = ((seq + 15u) >> 4) * 2176u;
                noc0_read_kv_pair_nb2(src_noc0, blk_base + hk * GL_KV_HEAD_BYTES,
                                      blk_base + (2u + hk) * GL_KV_HEAD_BYTES, kKvBuf0L1, kKvBuf0L1 + 16384u, k_bytes,
                                      GL_KV_HEAD_BYTES);
                noc0_wait_kv_pair();
                uint32_t r_win_lo[1] = {0u}, r_win_hi[1] = {seq};
                fa_scan_block_fpu_tiled(kQTiledL1, kKvBuf0L1, kKvBuf0L1 + 16384u, seq, 0u, 1u, L.is_global, kAttnScale,
                                        r_win_lo, r_win_hi, kOAccL1, sts);
            }
            const float inv_l = (sts[0].l > 0.0f) ? gl_rv::fast_rcp(sts[0].l) : 0.0f;
            const auto *oa = (const float *)kOAccL1;
            auto *o_row = (float *)GL_LOCAL_OUT_ADDR;
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                const float *src = oa + (ds * 8u) * 16u;
                float *dst = o_row + ds * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k] * inv_l;
            }
            FENCE();
            // 32-lane HW SFPU: RNE_BF16(o_row[128] * sigmoid(gate[128])) in ONE call (ZERO 128x scalar fast_sigmoid!)
            run_local_vec(GL_VEC_GATED_O_BF16, 1u, 8u, GL_LOCAL_OUT_ADDR, kGateHeadL1, GL_QKV_L1_ADDR);
            FENCE();
            noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + rank * 256u, GL_QKV_L1_ADDR, 256u);
        }
    } else if (causal_1split) {
        // Fast Zero-Merge 1-Split Causal FlashAttention (<= 4 KV blocks): 32 cores scan KV -> SFPU O_SCALE_GATED_BF16 -> 1-shot Core 0 write!
        if (rank < GL_Q_HEADS) {
            const uint32_t qh = rank;
            const uint32_t hk = qh >> 4;
            const uint32_t min_seq = cmd.seq_len[0];
            const uint32_t max_seq = cmd.seq_len[m_rows - 1u];
            const uint32_t min_ws = (L.is_global != 0u || min_seq <= GL_SWA_WINDOW) ? 0u : (min_seq - GL_SWA_WINDOW);

            auto *sts = (FaPartial *)GL_QKV_L1_ADDR;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                sts[r].m = -1e30f;
                sts[r].l = 0.0f;
            }
            constexpr uint32_t kQTiledL1 = GL_LOCAL_OUT_ADDR + 0x0000u;
            constexpr uint32_t kOutMatL1 = GL_LOCAL_OUT_ADDR + 0x1000u;
            constexpr uint32_t kBcastL1  = GL_LOCAL_OUT_ADDR + 0x2000u;
            constexpr uint32_t kOAccL1   = GL_LOCAL_OUT_ADDR + 0x3000u;
            constexpr uint32_t kKvBuf0L1 = GL_W_RING_ADDR + 0x20000u;
            constexpr uint32_t kKvBuf1L1 = GL_W_RING_ADDR + 0x28000u;
            fa_pack_q_tiled_bf16((const float *)kQHeadL1, m_rows, kQTiledL1);
            auto *oa_u32 = (uint32_t *)kOAccL1;
            for (uint32_t i = 0u; i < 1024u; ++i) oa_u32[i] = 0u;
            uint32_t r_win_lo[GL_MAX_M]{}, r_win_hi[GL_MAX_M]{};
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t r_seq = cmd.seq_len[r];
                r_win_lo[r] = (L.is_global != 0u || r_seq <= GL_SWA_WINDOW) ? 0u : (r_seq - GL_SWA_WINDOW);
                r_win_hi[r] = r_seq;
            }
            const uint32_t lb_start = min_ws >> 6;
            const uint32_t lb_end = (max_seq + 63u) >> 6;
            const uint32_t n_blk = (max_seq > min_ws) ? (lb_end - lb_start) : 0u;
            const uint32_t stag = rank & 7u;
            auto issue_blk = [&](uint32_t step_idx, uint32_t buf_l1, uint32_t &out_b0, uint32_t &out_nt) {
                const uint32_t lb = lb_start + ((step_idx + stag) % n_blk);
                const uint32_t b0 = lb << 6;
                const uint32_t b1 = b0 + 64u;
                const uint32_t c_hi = (max_seq < b1) ? max_seq : b1;
                const uint32_t nt = c_hi - b0;
                const uint32_t k_bytes = ((nt + 15u) >> 4) * 2176u;
                const uint32_t phys_blk = pt[lb];
                const uint32_t kv_bank = phys_blk & 7u;
                const uint32_t kv_local = phys_blk >> 3;
                const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
                noc0_read_kv_pair_nb2(src_noc0, blk_base + hk * GL_KV_HEAD_BYTES,
                                      blk_base + (2u + hk) * GL_KV_HEAD_BYTES, buf_l1, buf_l1 + 16384u, k_bytes,
                                      GL_KV_HEAD_BYTES);
                out_b0 = b0;
                out_nt = nt;
            };
            if (n_blk > 0u) {
                uint32_t b0 = 0u, nt = 0u;
                issue_blk(0u, kKvBuf0L1, b0, nt);
                for (uint32_t step = 0u; step < n_blk; ++step) {
                    noc0_wait_kv_pair();
                    const uint32_t cur_buf = (step & 1u) ? kKvBuf1L1 : kKvBuf0L1;
                    uint32_t nb0 = 0u, nnt = 0u;
                    if (step + 1u < n_blk) {
                        issue_blk(step + 1u, (step & 1u) ? kKvBuf0L1 : kKvBuf1L1, nb0, nnt);
                    }
                    fa_scan_block_fpu_tiled(kQTiledL1, cur_buf, cur_buf + 16384u, nt, b0, m_rows, L.is_global,
                                            kAttnScale, r_win_lo, r_win_hi, kOAccL1, sts);
                    b0 = nb0;
                    nt = nnt;
                }
            }
            auto *il_u32 = (uint32_t *)kBcastL1;
            for (uint32_t r = 0u; r < 8u; ++r) {
                const float inv_l = (r < m_rows && sts[r].l > 0.0f) ? gl_rv::fast_rcp(sts[r].l) : 0.0f;
                const uint32_t ub = gl_rv::f32_bits(inv_l);
                uint32_t *dst = il_u32 + r * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = ub;
            }
            FENCE();
            run_local_vec(GL_VEC_O_SCALE_GATED_BF16, 8u, 8u, kOAccL1, kRaw1L1, kOutMatL1, 0u, kBcastL1, 0u);
            if (m_rows < 8u) {
                for (uint32_t ds = 0u; ds < 8u; ++ds) {
                    auto *z = (uint32_t *)(kOutMatL1 + ds * 256u + m_rows * 32u);
                    const uint32_t nzw = (8u - m_rows) * 8u;
                    for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
                }
            }
            FENCE();
            noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + (rank * 8u) * 256u, kOutMatL1, 8u * 256u);
        }
    } else if (causal_pf) {
        // 96 cores = 32 Q heads x 3 token-granularity splits (DFlash2 verify / causal chunk<=8)!
        // When causal_pf && m_rows > 1, each KV block is loaded ONCE into L1 and scanned across all m_rows!
        if (rank < 96u) {
            const uint32_t qh = rank & 31u;
            const uint32_t part = rank >> 5; // 0, 1, 2
            const uint32_t hk = qh >> 4;
            const uint32_t min_seq = cmd.seq_len[0];
            const uint32_t max_seq = cmd.seq_len[m_rows - 1u];
            const uint32_t min_win_start = (L.is_global != 0u || min_seq <= GL_SWA_WINDOW) ? 0u : (min_seq - GL_SWA_WINDOW);
            const uint32_t n_tok = max_seq - min_win_start;
            const uint32_t tok_s = min_win_start + (n_tok * part) / 3u;
            const uint32_t tok_e = min_win_start + (n_tok * (part + 1u)) / 3u;

            auto *sts = (FaPartial *)GL_QKV_L1_ADDR;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                sts[r].m = -1e30f;
                sts[r].l = 0.0f;
                for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) sts[r].o[d] = 0.0f;
            }

            if (tok_s < tok_e) {
                const float *qbase = (const float *)kQHeadL1;
                const bool use_fpu = true;
                constexpr uint32_t kQTiledL1 = GL_LOCAL_OUT_ADDR + 0x0000u;
                constexpr uint32_t kOAccL1   = GL_LOCAL_OUT_ADDR + 0x3000u;
                uint32_t r_win_lo[GL_MAX_M]{}, r_win_hi[GL_MAX_M]{};
                if (use_fpu) {
                    fa_pack_q_tiled_bf16(qbase, m_rows, kQTiledL1);
                    auto *oa_u32 = (uint32_t *)kOAccL1;
                    for (uint32_t i = 0u; i < 1024u; ++i) oa_u32[i] = 0u;
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        const uint32_t r_seq = cmd.seq_len[r];
                        const uint32_t r_win = (L.is_global != 0u || r_seq <= GL_SWA_WINDOW) ? 0u : (r_seq - GL_SWA_WINDOW);
                        r_win_lo[r] = (r_win > tok_s) ? r_win : tok_s;
                        r_win_hi[r] = (r_seq < tok_e) ? r_seq : tok_e;
                    }
                }
                // 8-bank staggered block visitation + async double-buffered All-BFP8 KV DRAM prefetch!
                constexpr uint32_t kKvBuf0L1 = GL_W_RING_ADDR + 0x20000u;
                constexpr uint32_t kKvBuf1L1 = GL_W_RING_ADDR + 0x28000u;
                constexpr uint32_t kv_head_b = GL_KV_HEAD_BYTES;
                constexpr uint32_t k_strip_b = 2176u;
                const uint32_t lb_start = tok_s >> 6;
                const uint32_t lb_end = (tok_e + 63u) >> 6;
                const uint32_t n_blk = lb_end - lb_start;
                const uint32_t stag = rank & 7u;
                auto issue_blk = [&](uint32_t step_idx, uint32_t buf_l1, uint32_t &out_b0, uint32_t &out_clo,
                                     uint32_t &out_chi) {
                    const uint32_t lb = lb_start + ((step_idx + stag) % n_blk);
                    const uint32_t b0 = lb << 6;
                    const uint32_t b1 = b0 + 64u;
                    const uint32_t c_lo = (tok_s > b0) ? tok_s : b0;
                    const uint32_t c_hi = (tok_e < b1) ? tok_e : b1;
                    const uint32_t t1 = c_hi - b0;
                    const uint32_t k_bytes = ((t1 + 15u) >> 4) * k_strip_b;
                    const uint32_t phys_blk = pt[lb];
                    const uint32_t kv_bank = phys_blk & 7u;
                    const uint32_t kv_local = phys_blk >> 3;
                    const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                    const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
                    noc0_read_kv_pair_nb2(src_noc0, blk_base + hk * kv_head_b,
                                          blk_base + (2u + hk) * kv_head_b, buf_l1,
                                          buf_l1 + 16384u, k_bytes, kv_head_b);
                    out_b0 = b0;
                    out_clo = c_lo;
                    out_chi = c_hi;
                };
                uint32_t b0 = 0u, c_lo = 0u, c_hi = 0u;
                issue_blk(0u, kKvBuf0L1, b0, c_lo, c_hi);
                for (uint32_t step = 0u; step < n_blk; ++step) {
                    noc0_wait_kv_pair();
                    const uint32_t cur_buf = (step & 1u) ? kKvBuf1L1 : kKvBuf0L1;
                    uint32_t nb0 = 0u, nclo = 0u, nchi = 0u;
                    if (step + 1u < n_blk) {
                        issue_blk(step + 1u, (step & 1u) ? kKvBuf0L1 : kKvBuf1L1, nb0, nclo, nchi);
                    }
                    fa_scan_block_fpu_tiled(kQTiledL1, cur_buf, cur_buf + 16384u, c_hi - b0, b0, m_rows,
                                            L.is_global, kAttnScale, r_win_lo, r_win_hi, kOAccL1, sts);
                    b0 = nb0;
                    c_lo = nclo;
                    c_hi = nchi;
                }
                if (use_fpu) {
                    const auto *oa = (const uint32_t *)kOAccL1;
                    for (uint32_t r = 0u; r < m_rows; ++r) {
                        auto *od = (uint32_t *)sts[r].o;
                        for (uint32_t ds = 0u; ds < 8u; ++ds) {
                            const uint32_t *src = oa + (ds * 8u + r) * 16u;
                            uint32_t *dst = od + ds * 16u;
                            for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k];
                        }
                    }
                }
            }
            FENCE();
            noc0_write_sync(c.all_coords[qh], kFaRecvL1 + part * (GL_MAX_M * sizeof(FaPartial)),
                            GL_QKV_L1_ADDR, m_rows * sizeof(FaPartial));
        }
        sync_chip();

        // Cores 0..31: merge 3 partials for each row r, apply sigmoid(Gate), pack X_ACT -> Core 0
        if (rank < GL_Q_HEADS) {
            const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
            auto *tbuf = (uint16_t *)GL_QKV_L1_ADDR;
            auto *o_rows = (float *)GL_LOCAL_OUT_ADDR;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                float m_tot = -1e30f, l_tot = 0.0f;
                float *o_tot = o_rows + r * GL_HEAD_DIM;
                for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = 0.0f;
                for (uint32_t p = 0u; p < 3u; ++p) {
                    const auto *fp = (const FaPartial *)(kFaRecvL1 + (p * GL_MAX_M + r) * sizeof(FaPartial));
                    if (fp->l == 0.0f) continue;
                    if (fp->m > m_tot) {
                        const float alpha = gl_rv::fast_expf(m_tot - fp->m);
                        l_tot = l_tot * alpha + fp->l;
                        for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = o_tot[d] * alpha + fp->o[d];
                        m_tot = fp->m;
                    } else {
                        const float beta = gl_rv::fast_expf(fp->m - m_tot);
                        l_tot += fp->l * beta;
                        for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] += fp->o[d] * beta;
                    }
                }
                const float inv_l = (l_tot > 0.0f) ? gl_rv::fast_rcp(l_tot) : 0.0f;
                if (R == 1u) {
                    const float *gp = (const float *)kGateHeadL1 + r * GL_HEAD_DIM;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                        o_tot[d] = (o_tot[d] * inv_l) * gl_rv::fast_sigmoid(gp[d]);
                    }
                } else {
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] *= inv_l;
                }
            }
            if (R == 1u) {
                for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                    tbuf[d] = gl_rv::f32_to_bf16(o_rows[d]);
                }
                FENCE();
                noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + rank * 256u, GL_QKV_L1_ADDR, 256u);
            } else {
                // 32-lane SFPU: RNE_BF16(o * sigmoid(gate)) into kRaw0L1, then pure u32 transpose (ZERO soft-float!)
                run_local_vec(GL_VEC_GATED_O_BF16, 1u, m_rows * 8u, GL_LOCAL_OUT_ADDR, kGateHeadL1, kRaw0L1);
                const auto *g_u32 = (const uint32_t *)kRaw0L1;
                auto *t_u32 = (uint32_t *)GL_QKV_L1_ADDR;
                for (uint32_t t = 0u; t < 8u; ++t) {
                    for (uint32_t r = 0u; r < R; ++r) {
                        uint32_t *dst = t_u32 + (t * R + r) * 8u;
                        if (r < m_rows) {
                            const uint32_t *src = g_u32 + (r * 8u + t) * 8u;
                            for (uint32_t k = 0u; k < 8u; ++k) dst[k] = src[k];
                        } else {
                            for (uint32_t k = 0u; k < 8u; ++k) dst[k] = 0u;
                        }
                    }
                }
                FENCE();
                noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + (rank * 8u) * x_tile_bytes, GL_QKV_L1_ADDR, 8u * x_tile_bytes);
            }
        }
    } else {
        // Unified GQA-8 FlashDecoding for B=1..8 (!causal_pf):
        //   Each worker core handles 1 group of 8 Q heads sharing (slot r, kv_head hk) over 1 token split!
        if (m_rows > 1u) {
            // 120-core parallel QK-norm + RoPE (<= 3 rows/core), then deliver normalized Q to GQA-8 group cores!
            const uint32_t nc = c.num_cores;
            const uint32_t total_tasks = m_rows * GL_Q_HEADS;
            uint32_t slot = 0u;
            for (uint32_t t = rank; t < total_tasks; t += nc, ++slot) {
                const uint32_t r = t >> 5;
                const uint32_t qh = t & 31u;
                const uint32_t grp = r * 4u + (qh >> 3);
                const uint32_t q_in = qh & 7u;
                const uint32_t src_l1 = kFaRecvL1 + 0x8000u + slot * 512u;
                qk_norm_and_rope_128((float *)src_l1, L.is_global, cmd.rope_cos[r], cmd.rope_sin[r]);
                FENCE();
                const uint32_t es = eff_splits_for(r);
                for (uint32_t p = 0u; p < es; ++p) {
                    noc0_write_nb(c.all_coords[grp * gqa_splits + p], kQHeadL1 + q_in * 512u, src_l1, 512u);
                }
            }
            noc0_wait_writes();
            sync_chip();
        }

        const uint32_t active_workers = gqa_groups * gqa_splits;
        if (rank < active_workers) {
            const uint32_t grp = rank / gqa_splits;
            const uint32_t part = rank % gqa_splits;
            const uint32_t r = grp >> 2;
            const uint32_t hk = (grp >> 1) & 1u;
            const uint32_t hg = grp & 1u;
            const uint32_t es = eff_splits_for(r);

            if (part < es) {
                const uint32_t seq = cmd.seq_len[r];
                const uint32_t win_start = (L.is_global != 0u || seq <= GL_SWA_WINDOW) ? 0u : (seq - GL_SWA_WINDOW);
                const uint32_t n_tok = seq - win_start;
                const uint32_t tok_s = win_start + (n_tok * part) / es;
                const uint32_t tok_e = win_start + (n_tok * (part + 1u)) / es;

                auto *sts = (FaPartial *)GL_QKV_L1_ADDR;
                for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
                    sts[q_in].m = -1e30f;
                    sts[q_in].l = 0.0f;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) sts[q_in].o[d] = 0.0f;
                }

                if (tok_s < tok_e) {
                    const float *qbase = (const float *)kQHeadL1;
                    constexpr uint32_t kQTiledL1 = GL_LOCAL_OUT_ADDR + 0x0000u;
                    constexpr uint32_t kOAccL1   = GL_LOCAL_OUT_ADDR + 0x3000u;
                    const bool use_fpu = true;
                    uint32_t r_win_lo[8], r_win_hi[8];
                    if (use_fpu) {
                        fa_pack_q_tiled_bf16(qbase, 8u, kQTiledL1);
                        auto *oa_u32 = (uint32_t *)kOAccL1;
                        for (uint32_t i = 0u; i < 1024u; ++i) oa_u32[i] = 0u;
                        for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
                            r_win_lo[q_in] = tok_s;
                            r_win_hi[q_in] = tok_e;
                        }
                    }

                    constexpr uint32_t kKvBuf0L1 = GL_W_RING_ADDR + 0x20000u;
                    constexpr uint32_t kKvBuf1L1 = GL_W_RING_ADDR + 0x28000u;
                    constexpr uint32_t kv_head_b = GL_KV_HEAD_BYTES;
                    constexpr uint32_t k_strip_b = 2176u;
                    const uint32_t lb_start = tok_s >> 6;
                    const uint32_t lb_end = (tok_e + 63u) >> 6;
                    const uint32_t n_blk = lb_end - lb_start;
                    const uint32_t stag = rank & 7u;
                    auto issue_blk_g = [&](uint32_t step_idx, uint32_t buf_l1, uint32_t &out_b0, uint32_t &out_clo,
                                           uint32_t &out_chi) {
                        const uint32_t lb = lb_start + ((step_idx + stag) % n_blk);
                        const uint32_t b0 = lb << 6;
                        const uint32_t b1 = b0 + 64u;
                        const uint32_t c_lo = (tok_s > b0) ? tok_s : b0;
                        const uint32_t c_hi = (tok_e < b1) ? tok_e : b1;
                        const uint32_t t1 = c_hi - b0;
                        const uint32_t k_bytes = ((t1 + 15u) >> 4) * k_strip_b;
                        const uint32_t phys_blk = pt[r * pt_stride_u16 + lb];
                        const uint32_t kv_bank = phys_blk & 7u;
                        const uint32_t kv_local = phys_blk >> 3;
                        const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                        const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
                        noc0_read_kv_pair_nb2(src_noc0, blk_base + hk * kv_head_b,
                                              blk_base + (2u + hk) * kv_head_b, buf_l1,
                                              buf_l1 + 16384u, k_bytes, kv_head_b);
                        out_b0 = b0;
                        out_clo = c_lo;
                        out_chi = c_hi;
                    };
                    if (n_blk > 0u) {
                        uint32_t b0 = 0u, c_lo = 0u, c_hi = 0u;
                        issue_blk_g(0u, kKvBuf0L1, b0, c_lo, c_hi);
                        for (uint32_t step = 0u; step < n_blk; ++step) {
                            noc0_wait_kv_pair();
                            const uint32_t cur_buf = (step & 1u) ? kKvBuf1L1 : kKvBuf0L1;
                            uint32_t nb0 = 0u, nclo = 0u, nchi = 0u;
                            if (step + 1u < n_blk) {
                                issue_blk_g(step + 1u, (step & 1u) ? kKvBuf0L1 : kKvBuf1L1, nb0, nclo, nchi);
                            }
                            fa_scan_block_fpu_tiled(kQTiledL1, cur_buf, cur_buf + 16384u, c_hi - b0, b0, 8u,
                                                    L.is_global, kAttnScale, r_win_lo, r_win_hi, kOAccL1, sts);
                            b0 = nb0;
                            c_lo = nclo;
                            c_hi = nchi;
                        }
                    }
                    if (use_fpu) {
                        const auto *oa = (const uint32_t *)kOAccL1;
                        for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
                            auto *od = (uint32_t *)sts[q_in].o;
                            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                                const uint32_t *src = oa + (ds * 8u + q_in) * 16u;
                                uint32_t *dst = od + ds * 16u;
                                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k];
                            }
                        }
                    }
                }
                FENCE();
                const uint32_t qh_base = hk * 16u + hg * 8u;
                for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
                    noc0_write_nb(c.all_coords[qh_base + q_in],
                                  kFaRecvL1 + (r * gqa_splits + part) * sizeof(FaPartial),
                                  GL_QKV_L1_ADDR + q_in * sizeof(FaPartial), sizeof(FaPartial));
                }
                noc0_wait_writes();
            }
        }
        sync_chip();

        // Cores 0..31: merge 1..eff_splits partials per slot r, apply sigmoid(Gate), pack X_ACT -> Core 0!
        if (rank < GL_Q_HEADS) {
            const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
            auto *o_rows = (float *)GL_LOCAL_OUT_ADDR;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t es = eff_splits_for(r);
                float *o_tot = o_rows + r * GL_HEAD_DIM;
                if (es == 1u) {
                    const auto *fp = (const FaPartial *)(kFaRecvL1 + (r * gqa_splits) * sizeof(FaPartial));
                    const float inv_l = (fp->l > 0.0f) ? gl_rv::fast_rcp(fp->l) : 0.0f;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = fp->o[d] * inv_l;
                } else {
                    float m_tot = -1e30f, l_tot = 0.0f;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = 0.0f;
                    for (uint32_t p = 0u; p < es; ++p) {
                        const auto *fp = (const FaPartial *)(kFaRecvL1 + (r * gqa_splits + p) * sizeof(FaPartial));
                        if (fp->l == 0.0f) continue;
                        if (fp->m > m_tot) {
                            const float alpha = gl_rv::fast_expf(m_tot - fp->m);
                            l_tot = l_tot * alpha + fp->l;
                            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = o_tot[d] * alpha + fp->o[d];
                            m_tot = fp->m;
                        } else {
                            const float beta = gl_rv::fast_expf(fp->m - m_tot);
                            l_tot += fp->l * beta;
                            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] += fp->o[d] * beta;
                        }
                    }
                    const float inv_l = (l_tot > 0.0f) ? gl_rv::fast_rcp(l_tot) : 0.0f;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] *= inv_l;
                }
            }
            if (R == 1u) {
                FENCE();
                run_local_vec(GL_VEC_GATED_O_BF16, 1u, 8u, GL_LOCAL_OUT_ADDR, kGateHeadL1, GL_QKV_L1_ADDR);
                FENCE();
                noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + rank * 256u, GL_QKV_L1_ADDR, 256u);
            } else {
                run_local_vec(GL_VEC_GATED_O_BF16, 1u, m_rows * 8u, GL_LOCAL_OUT_ADDR, kGateHeadL1, kRaw0L1);
                const auto *g_u32 = (const uint32_t *)kRaw0L1;
                auto *t_u32 = (uint32_t *)GL_QKV_L1_ADDR;
                for (uint32_t t = 0u; t < 8u; ++t) {
                    for (uint32_t r = 0u; r < R; ++r) {
                        uint32_t *dst = t_u32 + (t * R + r) * 8u;
                        if (r < m_rows) {
                            const uint32_t *src = g_u32 + (r * 8u + t) * 8u;
                            for (uint32_t k = 0u; k < 8u; ++k) dst[k] = src[k];
                        } else {
                            for (uint32_t k = 0u; k < 8u; ++k) dst[k] = 0u;
                        }
                    }
                }
                FENCE();
                noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + (rank * 8u) * x_tile_bytes, GL_QKV_L1_ADDR, 8u * x_tile_bytes);
            }
        }
    }
    sync_chip();

    if (rank == 0u) {
        const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
        noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_Q_STRIPS * x_tile_bytes, false);
    }
    sync_chip();
}

// ---- Full Decode Step (Layers [layer_start .. layer_start + layer_count) + optional LM Head) ----

[[gnu::noinline]] static void run_decode_step() {
    const volatile GlDecCfg &c = cfg_ro();
    volatile GlDecCmd &cmd = cmd_rw();
    const uint32_t m_rows = cmd.m_rows;
    const uint32_t R = (m_rows == 1u) ? 1u : 8u;
    const uint32_t ch = c.dram_bank;

    uint32_t st_norm = 0u, st_qkvg = 0u, st_attn = 0u, st_o = 0u, st_gu = 0u, st_dn = 0u, st_lmh = 0u;

    // 1. Load initial FP32 hidden state shard from GL_DSCR_X_IN on DRAM ch 0 into GL_RESID_SHARD_ADDR
    if (c.core_rank == 0u) { cmd.stage_cycles[7] = 1u; FENCE(); }
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            noc0_read_sync(c.dram0_noc0,
                           c.scratch_dram_addr + GL_DSCR_X_IN + (r * GL_DIM + g * 16u) * 4u,
                           GL_RESID_SHARD_ADDR + (i * R + r) * 64u, 64u);
        }
    }
    sync_chip();

    // Cache compact page table ONCE for all 52 layers in unused top 16 KiB of GL_KV_SCRATCH_ADDR!
    constexpr uint32_t kCachedPtL1 = GL_KV_SCRATCH_ADDR + 0x8000u; // 16 KiB (0x154000..0x158000)
    const bool causal_pf = (cmd.flags & 16u) != 0u;
    const uint32_t pt_rows = causal_pf ? 1u : m_rows;
    uint32_t max_blk_needed = 1u;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const uint32_t b = (cmd.seq_len[r] + 63u) >> 6;
        if (b > max_blk_needed) max_blk_needed = b;
    }
    const uint32_t pt_row_bytes = ((max_blk_needed * 2u) + 63u) & ~63u;
    const uint16_t *cached_pt = nullptr;
    uint32_t cached_pt_stride_u16 = 2048u;
    if (pt_rows * pt_row_bytes <= 16384u) {
        if (c.core_rank == 0u) {
            for (uint32_t r = 0u; r < pt_rows; ++r) {
                noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PAGE_TABLE + r * 4096u,
                               kCachedPtL1 + r * pt_row_bytes, pt_row_bytes);
            }
            noc0_mcast_all(kCachedPtL1, kCachedPtL1, pt_rows * pt_row_bytes, false);
        }
        sync_chip();
        cached_pt = (const uint16_t *)kCachedPtL1;
        cached_pt_stride_u16 = pt_row_bytes >> 1;
    }

    const uint32_t l_end = cmd.layer_start + cmd.layer_count;
    const bool run_lmh = (cmd.flags & 2u) != 0u;
    const bool dump_hidden = (cmd.flags & 8u) != 0u;
    if (cmd.layer_count > 0u) {
        uint32_t tn0 = wall_clock();
        sharded_rmsnorm((const float *)GL_RESID_SHARD_ADDR, layer_ro(cmd.layer_start).norm_in_dram, 1e-5f, m_rows, R,
                        false, true);
        st_norm += wall_clock() - tn0;
    }
    for (uint32_t l = cmd.layer_start; l < l_end; ++l) {
        const volatile GlLayerDesc &L = layer_ro(l);

        // (a) (input_layernorm already fused into init or previous layer's post_ff!)
        // (b) QKV+Gate MVMUL
        if (c.core_rank == 0u) { cmd.stage_cycles[7] = 100u + l * 10u + 2u; FENCE(); }
        uint32_t t0 = wall_clock();
        uint32_t q0 = 0u, q1 = 0u;
        my_bank_range(GL_QKVG_SPB, q0, q1);
        run_mvmul_range(L.qkvg_dram, q0, q1, GL_DIM >> 4, L.qkvg_sb, L.attn_fmt, R);
        st_qkvg += wall_clock() - t0;

        // (c) Attention (QK-norm + RoPE/NoPE + KV write + FlashDecoding + sigmoid(gate)) -> X_ACT [R, 4096]
        if (c.core_rank == 0u) { cmd.stage_cycles[7] = 100u + l * 10u + 3u; FENCE(); }
        t0 = wall_clock();
        run_attention(L, m_rows, R, cached_pt, cached_pt_stride_u16);
        st_attn += wall_clock() - t0;

        // (d) O_proj MVMUL -> fused post_attention_layernorm + pre_feedforward_layernorm -> X_ACT [R, 6656]
        if (c.core_rank == 0u) { cmd.stage_cycles[7] = 100u + l * 10u + 4u; FENCE(); }
        t0 = wall_clock();
        run_mvmul_range(L.o_proj_dram, d0, d1, GL_Q_DIM >> 4, L.o_sb, L.attn_fmt, R);
        st_o += wall_clock() - t0;

        if (c.core_rank == 0u) { cmd.stage_cycles[7] = 100u + l * 10u + 5u; FENCE(); }
        t0 = wall_clock();
        sharded_rmsnorm_pair((const float *)GL_LOCAL_OUT_ADDR, L.norm_post_attn_dram, 1e-8f, L.norm_pre_ff_dram, 1e-5f,
                             m_rows, R);
        st_norm += wall_clock() - t0;

        // (f) MLP gate+up interleaved MVMUL + on-core SwiGLU -> X_ACT [R, 19968]
        if (c.core_rank == 0u) { cmd.stage_cycles[7] = 100u + l * 10u + 6u; FENCE(); }
        t0 = wall_clock();
        uint32_t p0 = 0u, p1 = 0u;
        my_bank_range(GL_INTER_SPB, p0, p1);
        run_mvmul_range(L.mlp_gu_dram, p0 * 2u, p1 * 2u, GL_DIM >> 4, L.gu_sb, L.mlp_fmt, R);
        // Sync before workers overwrite Core 0's GL_X_ACT_ADDR with SwiGLU output!
        sync_chip();

        if (c.core_rank == 0u) { cmd.stage_cycles[7] = 100u + l * 10u + 7u; FENCE(); }
        const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
        if (R == 8u) {
            run_local_vec(GL_VEC_SWIGLU_BF16, p1 - p0, 8u, GL_LOCAL_OUT_ADDR, GL_LOCAL_OUT_ADDR + 512u,
                          GL_QKV_L1_ADDR, 1024u, 1024u, 256u);
            if (m_rows < 8u) {
                for (uint32_t pi = 0u; pi < (p1 - p0); ++pi) {
                    auto *z = (uint32_t *)(GL_QKV_L1_ADDR + pi * 256u + m_rows * 32u);
                    const uint32_t nw = (8u - m_rows) * 8u;
                    for (uint32_t k = 0u; k < nw; ++k) z[k] = 0u;
                }
            }
        } else {
            for (uint32_t pi = 0u; pi < (p1 - p0); ++pi) {
                const float *gp = (const float *)(GL_LOCAL_OUT_ADDR + (pi * 2u) * 64u);
                const float *up = (const float *)(GL_LOCAL_OUT_ADDR + (pi * 2u + 1u) * 64u);
                auto *tbuf = (uint16_t *)(GL_QKV_L1_ADDR + pi * 32u);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    tbuf[k] = gl_rv::f32_to_bf16(gl_rv::fast_silu(gp[k]) * up[k]);
                }
            }
        }
        FENCE();
        for (uint32_t pi = 0u; pi < (p1 - p0); ++pi) {
            const uint32_t g = ch + 8u * (p0 + pi);
            noc0_write_nb(c.lead_noc0, GL_X_ACT_ADDR + g * x_tile_bytes, GL_QKV_L1_ADDR + pi * x_tile_bytes,
                          x_tile_bytes);
        }
        noc0_wait_writes();
        sync_chip();
        if (c.core_rank == 0u) {
            noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_INTER_STRIPS * x_tile_bytes, false);
        }
        sync_chip();
        st_gu += wall_clock() - t0;

        // (g) MLP down_proj MVMUL -> fused post_feedforward_layernorm + next input_layernorm (or norm_final)!
        if (c.core_rank == 0u) { cmd.stage_cycles[7] = 100u + l * 10u + 8u; FENCE(); }
        t0 = wall_clock();
        run_mvmul_range(L.mlp_down_dram, d0, d1, GL_INTER >> 4, L.down_sb, L.mlp_fmt, R);
        st_dn += wall_clock() - t0;

        if (c.core_rank == 0u) { cmd.stage_cycles[7] = 100u + l * 10u + 9u; FENCE(); }
        t0 = wall_clock();
        const uint32_t next_norm_dram =
            (l + 1u < l_end) ? layer_ro(l + 1u).norm_in_dram : ((run_lmh && !dump_hidden) ? c.norm_final_dram : 0u);
        sharded_rmsnorm_pair((const float *)GL_LOCAL_OUT_ADDR, L.norm_post_ff_dram, 1e-8f, next_norm_dram, 1e-5f,
                             m_rows, R);
        st_norm += wall_clock() - t0;

        // Optional DFlash2 target tap capture (flags & 32u) after target layers {1, 13, 25, 37, 49}
        if ((cmd.flags & 32u) != 0u && (l == 1u || l == 13u || l == 25u || l == 37u || l == 49u)) {
            const uint32_t ti = (l == 1u) ? 0u : (l == 13u) ? 1u : (l == 25u) ? 2u : (l == 37u) ? 3u : 4u;
            const uint32_t tap_base = c.scratch_dram_addr + GL_DSCR_TAPS + ti * GL_DSCR_TAP_STRIDE;
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < n_dim; ++i) {
                const uint32_t g = ch + 8u * (d0 + i);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    noc1_write_nb(c.dram0_noc1, tap_base + (r * GL_DIM + g * 16u) * 4u,
                                  GL_RESID_SHARD_ADDR + (i * R + r) * 64u, 64u, wr_issued, 0u);
                }
            }
            noc1_wait_writes(wr_issued);
        }
    }

    // Optional: dump final FP32 residual hidden state back to GL_DSCR_X_IN (for layer-by-layer parity!)
    if (dump_hidden) {
        for (uint32_t i = 0u; i < n_dim; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                noc1_write_sync(c.dram0_noc1,
                                c.scratch_dram_addr + GL_DSCR_X_IN + (r * GL_DIM + g * 16u) * 4u,
                                GL_RESID_SHARD_ADDR + (i * R + r) * 64u, 64u, 0u);
            }
        }
        sync_chip();
    }

    // Optional: Final Norm (already fused into last layer's post_ff when layer_count>0 && !dump_hidden!) + LM Head
    if (run_lmh) {
        uint32_t t0 = wall_clock();
        if (cmd.layer_count == 0u || dump_hidden) {
            sharded_rmsnorm((const float *)GL_RESID_SHARD_ADDR, c.norm_final_dram, 1e-5f, m_rows, R, false, true);
        }

        uint32_t v0 = 0u, v1 = 0u;
        my_bank_range(GL_VOCAB_SPB, v0, v1);

        struct LocalTop {
            uint32_t id[GL_MAX_M];
            float val[GL_MAX_M];
        };
        static_assert(sizeof(LocalTop) == 64u);
        auto *lt = (LocalTop *)GL_QKV_L1_ADDR;
        for (uint32_t r = 0u; r < GL_MAX_M; ++r) {
            lt->id[r] = 0u;
            lt->val[r] = -1e30f;
        }

        const bool dump_logits = (cmd.flags & 4u) != 0u;
        const bool want_top64 = (cmd.flags & 64u) != 0u;

        if (!dump_logits && !want_top64 && c.lmhead_bfp4_dram != 0u && (v1 - v0) <= 112u) {
            // RapidTT-style 100%-lossless 2-stage LM head (BFP4 full vocab -> exact BFP8 on candidates within 5.5 of max):
            run_mvmul_range(c.lmhead_bfp4_dram, v0, v1, GL_DIM >> 4, GL_DIM * 9u, GL_WFMT_BFP4, R);
            auto *strip_max = (float *)(GL_QKV_L1_ADDR + 0x1000u);
            for (uint32_t i = 0u; i < (v1 - v0); ++i) {
                const uint32_t g = ch + 8u * (v0 + i);
                const uint32_t tok_base = g * 16u;
                const auto *strip_p = (const float *)(GL_LOCAL_OUT_ADDR + i * R * 64u);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const float *rp = strip_p + r * 16u;
                    float sm = -1e30f;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        if (tok_base + k < GL_VOCAB_SIZE && rp[k] > sm) sm = rp[k];
                    }
                    strip_max[i * m_rows + r] = sm;
                    if (sm > lt->val[r]) lt->val[r] = sm;
                }
            }
            FENCE();
            noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + c.core_rank * 64u, GL_QKV_L1_ADDR, 64u);
            sync_chip();
            if (c.core_rank == 0u) {
                auto *gth = (float *)(GL_QKV_L1_ADDR + 0x0100u);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    float gm = -1e30f;
                    for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                        const auto *p = (const LocalTop *)(GL_REDUCE_BUF_ADDR + cr * 64u);
                        if (p->val[r] > gm) gm = p->val[r];
                    }
                    gth[r] = gm - 8.0f;
                }
                FENCE();
                noc0_mcast_all(GL_QKV_L1_ADDR + 0x0100u, GL_QKV_L1_ADDR + 0x0100u, 32u, false);
            }
            sync_chip();

            const auto *gth = (const float *)(GL_QKV_L1_ADDR + 0x0100u);
            for (uint32_t r = 0u; r < GL_MAX_M; ++r) { lt->id[r] = 0u; lt->val[r] = -1e30f; }
            for (uint32_t i = 0u; i < (v1 - v0); ++i) {
                bool cand = false;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    if (strip_max[i * m_rows + r] >= gth[r]) { cand = true; break; }
                }
                if (!cand) continue;
                const uint32_t s = v0 + i;
                run_mvmul_range(c.lmhead_dram, s, s + 1u, GL_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, R);
                const uint32_t tok_base = (ch + 8u * s) * 16u;
                const auto *strip_p = (const float *)GL_LOCAL_OUT_ADDR;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const float *rp = strip_p + r * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t tid = tok_base + k;
                        if (tid < GL_VOCAB_SIZE && rp[k] > lt->val[r]) {
                            lt->val[r] = rp[k];
                            lt->id[r] = tid;
                        }
                    }
                }
            }
            for (uint32_t r = 0u; r < m_rows; ++r) {
                lt->val[r] = kLogitSoftcap * gl_rv::fast_tanh(lt->val[r] * kLogitPreScale);
            }
            FENCE();
            noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + c.core_rank * 64u, GL_QKV_L1_ADDR, 64u);
        } else {
        run_mvmul_range(c.lmhead_dram, v0, v1, GL_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, R);

        // Optional per-core Top-8 tracker for fast on-device Top-64 sampling (flags & 64u)
        int32_t t8_ord[GL_MAX_M][8];
        uint32_t t8_id[GL_MAX_M][8];
        uint32_t t8_bits[GL_MAX_M][8];
        int32_t t8_min_ord[GL_MAX_M];
        uint32_t t8_min_idx[GL_MAX_M];
        if (want_top64) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                t8_min_ord[r] = -0x7FFFFFFF;
                t8_min_idx[r] = 0u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    t8_ord[r][j] = -0x7FFFFFFF;
                    t8_id[r][j] = 0u;
                    t8_bits[r][j] = 0xFF7FFFFFu;
                }
            }
        }

        for (uint32_t i = 0u; i < (v1 - v0); ++i) {
            const uint32_t g = ch + 8u * (v0 + i);
            const uint32_t tok_base = g * 16u;
            auto *strip_p = (float *)(GL_LOCAL_OUT_ADDR + i * R * 64u);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                float *rp = strip_p + r * 16u;
                if (dump_logits) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t tid = tok_base + k;
                        if (tid < GL_VOCAB_SIZE) {
                            const float capped = kLogitSoftcap * gl_rv::fast_tanh(rp[k] * kLogitPreScale);
                            rp[k] = capped;
                            if (capped > lt->val[r]) {
                                lt->val[r] = capped;
                                lt->id[r] = tid;
                            }
                        } else {
                            rp[k] = -1e30f;
                        }
                    }
                    if (tok_base < GL_VOCAB_SIZE) {
                        noc1_write_sync(c.dram0_noc1,
                                        c.scratch_dram_addr + GL_DSCR_LOGITS + (r * GL_VOCAB_PADDED + tok_base) * 4u,
                                        uint32_t(rp), 64u, 0u);
                    }
                } else {
                    const auto *ru = (const uint32_t *)rp;
                    int32_t cur_min = want_top64 ? t8_min_ord[r] : 0x7FFFFFFF;
                    uint32_t cur_min_i = want_top64 ? t8_min_idx[r] : 0u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t tid = tok_base + k;
                        if (tid < GL_VOCAB_SIZE) {
                            const float v = rp[k];
                            if (v > lt->val[r]) {
                                lt->val[r] = v;
                                lt->id[r] = tid;
                            }
                            if (want_top64) {
                                const uint32_t u = ru[k];
                                const int32_t o = f32_ord_bits(u);
                                if (o > cur_min) {
                                    t8_ord[r][cur_min_i] = o;
                                    t8_id[r][cur_min_i] = tid;
                                    t8_bits[r][cur_min_i] = u;
                                    int32_t nm = t8_ord[r][0];
                                    uint32_t ni = 0u;
                                    for (uint32_t j = 1u; j < 8u; ++j) {
                                        if (t8_ord[r][j] < nm) { nm = t8_ord[r][j]; ni = j; }
                                    }
                                    cur_min = nm;
                                    cur_min_i = ni;
                                }
                            }
                        }
                    }
                    if (want_top64) {
                        t8_min_ord[r] = cur_min;
                        t8_min_idx[r] = cur_min_i;
                    }
                }
            }
        }
        if (!dump_logits) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                lt->val[r] = kLogitSoftcap * gl_rv::fast_tanh(lt->val[r] * kLogitPreScale);
            }
        }
        FENCE();
        noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + c.core_rank * 64u, GL_QKV_L1_ADDR, 64u);
        if (want_top64 && !dump_logits) {
            // Ensure all cores finished lm_head weight streaming before writing into peers' GL_W_RING_ADDR!
            sync_chip();
            auto *t8_out = (GlTop16Entry *)(GL_QKV_L1_ADDR + 0x1000u);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    t8_out[r * 8u + j].id = t8_id[r][j];
                    t8_out[r * 8u + j].val =
                        kLogitSoftcap * gl_rv::fast_tanh(gl_rv::bits_f32(t8_bits[r][j]) * kLogitPreScale);
                }
            }
            FENCE();
            for (uint32_t r = 0u; r < m_rows; ++r) {
                noc0_write_nb(c.all_coords[r], GL_W_RING_ADDR + c.core_rank * 64u,
                              GL_QKV_L1_ADDR + 0x1000u + r * 64u, 64u);
            }
            noc0_wait_writes();
        }
        } // end else (full BFP8 / dump_logits / want_top64)
        sync_chip();

        if (c.core_rank == 0u) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                uint32_t best_id = 0u;
                float best_val = -1e30f;
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                    const auto *p = (const LocalTop *)(GL_REDUCE_BUF_ADDR + cr * 64u);
                    if (p->val[r] > best_val) {
                        best_val = p->val[r];
                        best_id = p->id[r];
                    }
                }
                cmd.top1_token[r] = best_id;
                cmd.top1_logit[r] = best_val;
            }
        }
        if (want_top64 && !dump_logits && c.core_rank < m_rows) {
            const uint32_t n_cand = c.num_cores * 8u;
            auto *cands = (GlTop16Entry *)GL_W_RING_ADDR;
            auto *top64 = (GlTop16Entry *)(GL_QKV_L1_ADDR + 0x2000u);
            for (uint32_t k = 0u; k < GL_TOP_SAMPLE_K; ++k) {
                uint32_t best_j = 0u;
                float best_v = -1e30f;
                for (uint32_t j = 0u; j < n_cand; ++j) {
                    if (cands[j].val > best_v) {
                        best_v = cands[j].val;
                        best_j = j;
                    }
                }
                top64[k] = cands[best_j];
                cands[best_j].val = -1e30f;
            }
            FENCE();
            noc1_write_sync(c.dram0_noc1, c.scratch_dram_addr + GL_DSCR_TOP_OUT + c.core_rank * (GL_TOP_SAMPLE_K * 8u),
                            GL_QKV_L1_ADDR + 0x2000u, GL_TOP_SAMPLE_K * 8u, 0u);
        }
        st_lmh += wall_clock() - t0;
    }

    if (c.core_rank == 0u) {
        cmd.stage_cycles[0] = st_norm;
        cmd.stage_cycles[1] = st_qkvg;
        cmd.stage_cycles[2] = st_attn;
        cmd.stage_cycles[3] = st_o;
        cmd.stage_cycles[4] = st_gu;
        cmd.stage_cycles[5] = st_dn;
        cmd.stage_cycles[6] = st_lmh;
    }
}

// ---- DFlash2 Bare-Metal 5-Layer Drafter (GL_CMD_DFLASH_APPEND_CTX & GL_CMD_DFLASH_STEP) ----

static void dflash_conv_prepare(uint32_t proj_dram, uint32_t base_dram, uint32_t proj_sb, uint32_t proj_fmt,
                                uint32_t m_rows, uint32_t R) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t ch = c.dram_bank;
    const uint32_t out_stride = R * 64u;
    constexpr uint32_t kDynBufL1 = GL_W_RING_ADDR + 0x20000u; // 104 * 512 = 53,248 B

    // 1. kernel_projection: [1664, 6656] -> 104 strips (13 strips/bank)
    uint32_t p0 = 0u, p1 = 0u;
    my_bank_range(GL_DFLASH_CONV_SPB, p0, p1);
    run_mvmul_range(proj_dram, p0, p1, GL_DIM >> 4, proj_sb, proj_fmt, R);
    sync_chip();

    for (uint32_t i = 0u; i < (p1 - p0); ++i) {
        const uint32_t g = ch + 8u * (p0 + i);
        noc0_write_nb(c.lead_noc0, kDynBufL1 + g * out_stride, GL_LOCAL_OUT_ADDR + i * out_stride, out_stride);
    }
    noc0_wait_writes();
    sync_chip();
    if (c.core_rank == 0u) {
        noc0_mcast_all(kDynBufL1, kDynBufL1, 104u * out_stride, false);
    }
    sync_chip();

    // 2. Each core applies phase-0 conv on its own `n_dim` strips (group g == dim strip g!) and saves phase-1 dyn
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;
    const float *h_norm = (const float *)(GL_RESID_SHARD_ADDR + 0x800u);
    auto *dyn_fin = (float *)(GL_NORM_SHARD_ADDR + 0x200u); // [n_dim][2][8] = <= 256 B
    auto *base_tmp = (float *)(GL_QKV_L1_ADDR + 0x1000u);   // [2][16] = 128 B
    const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
    auto *tile_buf = (uint16_t *)GL_QKV_L1_ADDR;

    auto read_dyn = [&](uint32_t phase, uint32_t off, uint32_t g, uint32_t r) -> float {
        const uint32_t idx = ((phase * 2u + off) * GL_DIM_STRIPS) + g;
        const uint32_t s = idx >> 4;
        const uint32_t lane = idx & 15u;
        return ((const float *)(kDynBufL1 + s * out_stride))[r * 16u + lane];
    };

    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        // Load base_kernel[0][0] and base_kernel[0][1] for strip g
        noc0_read_sync(c.dram0_noc0, base_dram + (0u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp), 64u);
        noc0_read_sync(c.dram0_noc0, base_dram + (1u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + 16u), 64u);
        const float *b0 = base_tmp;
        const float *b1 = base_tmp + 16u;

        // Save phase-1 dynamic weights for conv.finish!
        for (uint32_t r = 0u; r < m_rows; ++r) {
            dyn_fin[(i * 2u + 0u) * GL_MAX_M + r] = read_dyn(1u, 0u, g, r);
            dyn_fin[(i * 2u + 1u) * GL_MAX_M + r] = read_dyn(1u, 1u, g, r);
        }

        // Compute phase-0 conv -> BF16 tiles
        for (uint32_t r = 0u; r < R; ++r) {
            uint16_t *dst = tile_buf + r * 16u;
            if (r < m_rows) {
                const float d0v = read_dyn(0u, 0u, g, r);
                const float d1v = (r > 0u) ? read_dyn(0u, 1u, g, r) : 0.0f;
                const float *cur_h = h_norm + (i * R + r) * 16u;
                const float *prev_h = (r > 0u) ? (h_norm + (i * R + (r - 1u)) * 16u) : nullptr;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    float v = (b0[k] + d0v) * cur_h[k];
                    if (prev_h != nullptr) {
                        v += (b1[k] + d1v) * prev_h[k];
                    }
                    dst[k] = gl_rv::f32_to_bf16(v);
                }
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
            }
        }
        FENCE();
        noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + g * x_tile_bytes, GL_QKV_L1_ADDR, x_tile_bytes);
    }
    sync_chip();
    if (c.core_rank == 0u) {
        noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_DIM_STRIPS * x_tile_bytes, false);
    }
    sync_chip();
}

static void dflash_conv_finish_add(uint32_t base_dram, uint32_t m_rows, uint32_t R) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t ch = c.dram_bank;
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    const float *src = (const float *)GL_LOCAL_OUT_ADDR;
    float *resid = (float *)GL_RESID_SHARD_ADDR;
    const float *dyn_fin = (const float *)(GL_NORM_SHARD_ADDR + 0x200u);
    auto *base_tmp = (float *)(GL_QKV_L1_ADDR + 0x1000u);

    uint32_t b_rd = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, base_dram + (2u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u), 64u, 4u, 0u);
        noc0_read_raw(c.dram0_noc0, base_dram + (3u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u + 16u), 64u, 4u, 0u);
        b_rd += 2u;
    }
    if (n_dim > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - b_rd) < 0 || !noc_id_idle(kNoc0, 4u)) {}
        FENCE();
    }

    for (uint32_t i = 0u; i < n_dim; ++i) {
        const float *b0 = base_tmp + i * 32u;
        const float *b1 = b0 + 16u;

        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float d0v = dyn_fin[(i * 2u + 0u) * GL_MAX_M + r];
            const float d1v = (r > 0u) ? dyn_fin[(i * 2u + 1u) * GL_MAX_M + r] : 0.0f;
            const float *cur_s = src + (i * R + r) * 16u;
            const float *prev_s = (r > 0u) ? (src + (i * R + (r - 1u)) * 16u) : nullptr;
            float *dst = resid + (i * R + r) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                float v = (b0[k] + d0v) * cur_s[k];
                if (prev_s != nullptr) {
                    v += (b1[k] + d1v) * prev_s[k];
                }
                dst[k] += v;
            }
        }
    }
}

[[gnu::noinline]] static void run_dflash_append_ctx() {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDecCmd &cmd = cmd_rw();
    const volatile GlDflashDesc &df = dflash_ro();
    const uint32_t c_rows = cmd.m_rows;
    const uint32_t R = (c_rows == 1u) ? 1u : 8u;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;

    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    // 1. Project 5 concatenated target taps via fc.0..fc.4 -> accumulate FP32 into GL_RESID_SHARD_ADDR
    const bool from_pf64 = (cmd.layer_count == GL_PF_MAX_C);
    const uint32_t tap_row_off = from_pf64 ? cmd.layer_start : 0u;
    const uint32_t tap_region = from_pf64 ? GL_DSCR_PF_TAPS : GL_DSCR_TAPS;
    const uint32_t tap_stride = from_pf64 ? GL_DSCR_PF_TAP_STRIDE : GL_DSCR_TAP_STRIDE;
    for (uint32_t t = 0u; t < 5u; ++t) {
        const uint32_t tap_base = c.scratch_dram_addr + tap_region + t * tap_stride;
        auto *tile_buf = (uint16_t *)GL_QKV_L1_ADDR;
        auto *f32_tmp = (float *)(GL_QKV_L1_ADDR + 0x1000u);
        for (uint32_t i = 0u; i < n_dim; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            for (uint32_t r = 0u; r < R; ++r) {
                uint16_t *dst = tile_buf + r * 16u;
                if (r < c_rows) {
                    noc0_read_sync(c.dram0_noc0, tap_base + ((tap_row_off + r) * GL_DIM + g * 16u) * 4u,
                                   uint32_t(f32_tmp), 64u);
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(f32_tmp[k]);
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                }
            }
            FENCE();
            noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + g * x_tile_bytes, GL_QKV_L1_ADDR, x_tile_bytes);
        }
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_DIM_STRIPS * x_tile_bytes, false);
        }
        sync_chip();

        run_mvmul_range(df.fc_dram[t], d0, d1, GL_DIM >> 4, df.fc_sb, df.fc_fmt, R);
        auto *resid = (float *)GL_RESID_SHARD_ADDR;
        const auto *out = (const float *)GL_LOCAL_OUT_ADDR;
        const uint32_t n_floats = n_dim * R * 16u;
        if (t == 0u) {
            for (uint32_t k = 0u; k < n_floats; ++k) resid[k] = out[k];
        } else {
            for (uint32_t k = 0u; k < n_floats; ++k) resid[k] += out[k];
        }
        sync_chip();
    }

    // 2. hidden_norm -> tiled BF16 ctx in GL_X_ACT_ADDR (stays constant for all 5 drafter layers!)
    sharded_rmsnorm((const float *)GL_RESID_SHARD_ADDR, df.hidden_norm_dram, 1e-5f, c_rows, R, false, true);

    // 3. For each drafter layer 0..4: kv_proj (strips 32..48 of qkv_dram) -> k_norm + RoPE -> write head-striped ring!
    constexpr uint32_t kRaw0L1 = GL_W_RING_ADDR + 0x00000u;
    constexpr uint32_t kRaw1L1 = GL_W_RING_ADDR + 0x02000u;
    const uint32_t out_stride = R * 64u;
    uint32_t k0 = 0u, k1 = 0u;
    my_bank_range(16u, k0, k1);

    for (uint32_t dl = 0u; dl < df.num_layers; ++dl) {
        const volatile GlDflashLayerDesc &DL = df.layers[dl];
        run_mvmul_range(DL.qkv_dram, 32u + k0, 32u + k1, GL_DIM >> 4, DL.qkv_sb, DL.attn_fmt, R);
        sync_chip();

        for (uint32_t i = 0u; i < (k1 - k0); ++i) {
            const uint32_t g_rel = ch + 8u * (k0 + i);
            const uint32_t src_l1 = GL_LOCAL_OUT_ADDR + i * out_stride;
            if (g_rel < 64u) {
                const uint32_t hk = g_rel >> 3;
                noc0_write_sync(c.all_coords[hk], kRaw0L1 + (g_rel & 7u) * out_stride, src_l1, out_stride);
            } else {
                const uint32_t hk = (g_rel - 64u) >> 3;
                noc0_write_sync(c.all_coords[hk], kRaw1L1 + (g_rel & 7u) * out_stride, src_l1, out_stride);
            }
        }
        sync_chip();

        if (rank < GL_DFLASH_KV_HEADS) {
            const uint32_t hk = rank;
            auto *kn_w = (float *)(GL_QKV_L1_ADDR + 0x2000u);
            noc0_read_sync(c.dram0_noc0, DL.k_norm_dram, uint32_t(kn_w), GL_HEAD_DIM * 4u);
            auto *tmp_k = (float *)GL_QKV_L1_ADDR;
            auto *tmp_v = (float *)(GL_QKV_L1_ADDR + 512u);
            auto *kv_bf16 = (uint16_t *)GL_KV_SCRATCH_ADDR;
            const uint32_t ring_base = df.kv_ring_base + dl * GL_DFLASH_LAYER_KV_BYTES;
            const uint32_t dst_noc1 = c.dram_ch_noc1[hk];

            for (uint32_t r = 0u; r < c_rows; ++r) {
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const auto *sk = (const float *)(kRaw0L1 + s * out_stride) + r * 16u;
                    const auto *sv = (const float *)(kRaw1L1 + s * out_stride) + r * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        tmp_k[s * 16u + k] = sk[k];
                        tmp_v[s * 16u + k] = sv[k];
                    }
                }
                qk_norm_and_rope_128_w(tmp_k, kn_w, 0u, cmd.rope_cos[r], cmd.rope_sin[r]);
                for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                    kv_bf16[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                    kv_bf16[128u + d] = gl_rv::f32_to_bf16(tmp_v[d]);
                }
                FENCE();
                const uint32_t slot_p = cmd.pos[r] & (GL_DFLASH_RING_SIZE - 1u);
                noc1_write_sync(dst_noc1, ring_base + slot_p * 256u, GL_KV_SCRATCH_ADDR, 256u, hk);
                noc1_write_sync(dst_noc1, ring_base + 524288u + slot_p * 256u, GL_KV_SCRATCH_ADDR + 256u, 256u, hk);
            }
        }
        sync_chip();
    }
}

[[gnu::noinline]] static void dflash_run_attention(const volatile GlDflashLayerDesc &DL, uint32_t dl, uint32_t m_rows, uint32_t R,
                                 uint32_t ctx_len) {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDecCmd &cmd = cmd_rw();
    const volatile GlDflashDesc &df = dflash_ro();
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t out_stride = R * 64u;

    constexpr uint32_t kRaw0L1 = GL_W_RING_ADDR + 0x00000u;
    constexpr uint32_t kRaw1L1 = GL_W_RING_ADDR + 0x02000u;
    constexpr uint32_t kQHeadL1 = GL_W_RING_ADDR + 0x04000u;  // [8, 128] FP32 = 4 KiB
    constexpr uint32_t kBlkKL1 = GL_W_RING_ADDR + 0x06000u;   // [8, 128] BF16 = 2 KiB
    constexpr uint32_t kBlkVL1 = GL_W_RING_ADDR + 0x06800u;   // [8, 128] BF16 = 2 KiB
    constexpr uint32_t kFaRecvL1 = GL_W_RING_ADDR + 0x10000u; // 3 * 8 * 528 = 12.7 KiB

    // 1. QKV MVMUL (48 strips/bank = 384 strips: Q=0..255, K=256..319, V=320..383)
    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(GL_DFLASH_QKV_SPB, q0, q1);
    run_mvmul_range(DL.qkv_dram, q0, q1, GL_DIM >> 4, DL.qkv_sb, DL.attn_fmt, R);
    sync_chip();

    for (uint32_t i = 0u; i < (q1 - q0); ++i) {
        const uint32_t g = ch + 8u * (q0 + i);
        const uint32_t src_l1 = GL_LOCAL_OUT_ADDR + i * out_stride;
        if (g < 256u) {
            const uint32_t qh = g >> 3;
            noc0_write_nb(c.all_coords[qh], kRaw0L1 + (g & 7u) * out_stride, src_l1, out_stride);
        } else if (g < 320u) {
            const uint32_t hk = (g - 256u) >> 3;
            noc0_write_nb(c.all_coords[32u + hk], kRaw0L1 + (g & 7u) * out_stride, src_l1, out_stride);
        } else {
            const uint32_t hk = (g - 320u) >> 3;
            noc0_write_nb(c.all_coords[32u + hk], kRaw1L1 + (g & 7u) * out_stride, src_l1, out_stride);
        }
    }
    noc0_wait_writes();
    sync_chip();

    // 2. Parallel QK-norm + RoPE: cores 0..31 process Q, cores 32..39 process block K/V
    auto unpack_8 = [&](uint32_t raw_base, uint32_t r, float *dst128) {
        for (uint32_t s = 0u; s < 8u; ++s) {
            const auto *sp = (const float *)(raw_base + s * out_stride) + r * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dst128[s * 16u + k] = sp[k];
        }
    };

    const uint32_t ctx_start_top = (ctx_len > GL_DFLASH_RING_SIZE) ? (ctx_len - GL_DFLASH_RING_SIZE) : 0u;
    const uint32_t n_ctx_top = ctx_len - ctx_start_top;
    const bool df_1split = (n_ctx_top <= 128u);

    if (rank < GL_Q_HEADS) {
        auto *qn_w = (float *)GL_QKV_L1_ADDR;
        noc0_read_sync(c.dram0_noc0, DL.q_norm_dram, uint32_t(qn_w), GL_HEAD_DIM * 4u);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            float *qdst = (float *)kQHeadL1 + r * GL_HEAD_DIM;
            unpack_8(kRaw0L1, r, qdst);
            qk_norm_and_rope_128_w(qdst, qn_w, 0u, cmd.rope_cos[r], cmd.rope_sin[r]);
        }
        FENCE();
        if (!df_1split) {
            const uint32_t q_bytes = m_rows * GL_HEAD_DIM * 4u;
            noc0_write_nb(c.all_coords[rank + 32u], kQHeadL1, kQHeadL1, q_bytes);
            noc0_write_nb(c.all_coords[rank + 64u], kQHeadL1, kQHeadL1, q_bytes);
            noc0_wait_writes();
        }
    } else if (rank < GL_Q_HEADS + GL_DFLASH_KV_HEADS) {
        const uint32_t hk = rank - GL_Q_HEADS;
        auto *kn_w = (float *)GL_QKV_L1_ADDR;
        noc0_read_sync(c.dram0_noc0, DL.k_norm_dram, uint32_t(kn_w), GL_HEAD_DIM * 4u);
        auto *tmp_k = (float *)(GL_QKV_L1_ADDR + 512u);
        auto *tmp_v = (float *)(GL_QKV_L1_ADDR + 1024u);
        auto *bk = (uint16_t *)kBlkKL1;
        auto *bv = (uint16_t *)kBlkVL1;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            unpack_8(kRaw0L1, r, tmp_k);
            qk_norm_and_rope_128_w(tmp_k, kn_w, 0u, cmd.rope_cos[r], cmd.rope_sin[r]);
            unpack_8(kRaw1L1, r, tmp_v);
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                bk[r * GL_HEAD_DIM + d] = gl_rv::f32_to_bf16(tmp_k[d]);
                bv[r * GL_HEAD_DIM + d] = gl_rv::f32_to_bf16(tmp_v[d]);
            }
        }
        FENCE();
        // Send block K & V (4 KiB total) to the 4 Q-head cores owning hk (part == 0)!
        const uint32_t blk_bytes = m_rows * 256u;
        for (uint32_t gq = 0u; gq < 4u; ++gq) {
            const uint32_t qh = hk * 4u + gq;
            noc0_write_nb(c.all_coords[qh], kBlkKL1, kBlkKL1, blk_bytes);
            noc0_write_nb(c.all_coords[qh], kBlkVL1, kBlkVL1, blk_bytes);
        }
        noc0_wait_writes();
    }
    sync_chip();

    // 3. Non-Causal Sliding-Window FlashAttention over [ctx_ring, block] (1-split zero-merge for ctx<=128, 3-split otherwise!)
    if (rank < (df_1split ? GL_Q_HEADS : 96u)) {
        const uint32_t qh = rank & 31u;
        const uint32_t part = rank >> 5;
        const uint32_t hk = qh >> 2;
        const uint32_t ctx_start = ctx_start_top;
        const uint32_t n_ctx = n_ctx_top;
        const uint32_t tok_s = df_1split ? ctx_start : (ctx_start + (n_ctx * part) / 3u);
        const uint32_t tok_e = df_1split ? ctx_len : (ctx_start + (n_ctx * (part + 1u)) / 3u);

        auto *sts = (FaPartial *)GL_QKV_L1_ADDR;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            sts[r].m = -1e30f;
            sts[r].l = 0.0f;
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) sts[r].o[d] = 0.0f;
        }
        const float *qbase = (const float *)kQHeadL1;
        const auto *k_u32 = (const uint32_t *)GL_KV_SCRATCH_ADDR;
        const auto *v_u32 = (const uint32_t *)(GL_KV_SCRATCH_ADDR + 16384u);
        const uint32_t ring_base = df.kv_ring_base + dl * GL_DFLASH_LAYER_KV_BYTES;
        const uint32_t src_noc0 = c.dram_ch_noc0[hk];

        constexpr uint32_t kQTiledL1 = GL_LOCAL_OUT_ADDR + 0x4000u;
        uint32_t r_win_lo[GL_MAX_M]{}, r_win_hi[GL_MAX_M]{};
        fa_pack_q_tiled_bf16(qbase, m_rows, kQTiledL1);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t q_pos = cmd.pos[r];
            r_win_lo[r] = (q_pos >= GL_DFLASH_RING_SIZE) ? (q_pos - GL_DFLASH_RING_SIZE + 1u) : 0u;
            r_win_hi[r] = ctx_len;
        }

        uint32_t cur = tok_s;
        while (cur < tok_e) {
            const uint32_t slot0 = cur & (GL_DFLASH_RING_SIZE - 1u);
            const uint32_t until_wrap = GL_DFLASH_RING_SIZE - slot0;
            uint32_t nt = tok_e - cur;
            if (nt > 64u) nt = 64u;
            if (nt > until_wrap) nt = until_wrap;

            noc0_read_kv_pair(src_noc0, ring_base + slot0 * 256u, ring_base + 524288u + slot0 * 256u,
                              GL_KV_SCRATCH_ADDR, GL_KV_SCRATCH_ADDR + 16384u, nt * 256u);

            if (nt >= 8u) {
                fa_scan_block_fpu(kQTiledL1, k_u32, v_u32, nt, cur, m_rows, kDflashAttnScale, r_win_lo, r_win_hi, sts);
            } else {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t lo = (cur > r_win_lo[r]) ? cur : r_win_lo[r];
                    const uint32_t hi = cur + nt;
                    if (lo < hi) {
                        const uint32_t off = lo - cur;
                        fa_scan_block_1q_scale(qbase + r * GL_HEAD_DIM, k_u32 + off * 64u, v_u32 + off * 64u,
                                               hi - lo, kDflashAttnScale, sts[r]);
                    }
                }
            }
            cur += nt;
        }

        // Part 0 also scans all m_rows block tokens non-causally!
        if (part == 0u) {
            const auto *bk_u32 = (const uint32_t *)kBlkKL1;
            const auto *bv_u32 = (const uint32_t *)kBlkVL1;
            uint32_t b_lo[GL_MAX_M]{}, b_hi[GL_MAX_M]{};
            for (uint32_t r = 0u; r < m_rows; ++r) { b_lo[r] = 0u; b_hi[r] = m_rows; }
            if (m_rows >= 8u) {
                fa_scan_block_fpu(kQTiledL1, bk_u32, bv_u32, m_rows, 0u, m_rows, kDflashAttnScale, b_lo, b_hi, sts);
            } else {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    fa_scan_block_1q_scale(qbase + r * GL_HEAD_DIM, bk_u32, bv_u32, m_rows, kDflashAttnScale, sts[r]);
                }
            }
        }
        FENCE();
        if (df_1split) {
            const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
            auto *tbuf = (uint16_t *)GL_LOCAL_OUT_ADDR;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float inv_l = (sts[r].l > 0.0f) ? gl_rv::fast_rcp(sts[r].l) : 0.0f;
                for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) sts[r].o[d] *= inv_l;
            }
            for (uint32_t t = 0u; t < 8u; ++t) {
                for (uint32_t r = 0u; r < R; ++r) {
                    uint16_t *dst = tbuf + (t * R + r) * 16u;
                    if (r < m_rows) {
                        const float *op = sts[r].o + t * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(op[k]);
                    } else {
                        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                    }
                }
            }
            FENCE();
            noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + (rank * 8u) * x_tile_bytes, GL_LOCAL_OUT_ADDR,
                            8u * x_tile_bytes);
        } else {
            noc0_write_sync(c.all_coords[qh], kFaRecvL1 + part * (GL_MAX_M * sizeof(FaPartial)),
                            GL_QKV_L1_ADDR, m_rows * sizeof(FaPartial));
        }
    }
    sync_chip();

    // 4. Cores 0..31 merge 3 partials (when !df_1split) -> pack X_ACT [R, 4096] -> Core 0 -> mcast
    if (!df_1split) {
        if (rank < GL_Q_HEADS) {
        const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
        auto *tbuf = (uint16_t *)GL_QKV_L1_ADDR;
        auto *o_rows = (float *)GL_LOCAL_OUT_ADDR;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            float m_tot = -1e30f, l_tot = 0.0f;
            float *o_tot = o_rows + r * GL_HEAD_DIM;
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = 0.0f;
            for (uint32_t p = 0u; p < 3u; ++p) {
                const auto *fp = (const FaPartial *)(kFaRecvL1 + (p * GL_MAX_M + r) * sizeof(FaPartial));
                if (fp->l == 0.0f) continue;
                if (fp->m > m_tot) {
                    const float alpha = gl_rv::fast_expf(m_tot - fp->m);
                    l_tot = l_tot * alpha + fp->l;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = o_tot[d] * alpha + fp->o[d];
                    m_tot = fp->m;
                } else {
                    const float beta = gl_rv::fast_expf(fp->m - m_tot);
                    l_tot += fp->l * beta;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] += fp->o[d] * beta;
                }
            }
            const float inv_l = (l_tot > 0.0f) ? gl_rv::fast_rcp(l_tot) : 0.0f;
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] *= inv_l;
        }
        for (uint32_t t = 0u; t < 8u; ++t) {
            for (uint32_t r = 0u; r < R; ++r) {
                uint16_t *dst = tbuf + (t * R + r) * 16u;
                if (r < m_rows) {
                    const float *op = o_rows + r * GL_HEAD_DIM + t * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(op[k]);
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                }
            }
        }
        FENCE();
        noc0_write_sync(c.lead_noc0, GL_X_ACT_ADDR + (rank * 8u) * x_tile_bytes, GL_QKV_L1_ADDR, 8u * x_tile_bytes);
        }
        sync_chip();
    }
    if (rank == 0u) {
        const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
        noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_Q_STRIPS * x_tile_bytes, false);
    }
    sync_chip();
}

[[gnu::noinline]] static void run_dflash_step() {
    const volatile GlDecCfg &c = cfg_ro();
    volatile GlDecCmd &cmd = cmd_rw();
    const volatile GlDflashDesc &df = dflash_ro();
    const uint32_t m_rows = cmd.m_rows; // 2..8 (usually 8 = 1 anchor + 7 masks)
    const uint32_t R = 8u;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t ctx_len = cmd.seq_len[0];

    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    // 1. Load noise_embedding[0..m_rows-1] from GL_DSCR_X_IN into GL_RESID_SHARD_ADDR
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            noc0_read_sync(c.dram0_noc0,
                           c.scratch_dram_addr + GL_DSCR_X_IN + (r * GL_DIM + g * 16u) * 4u,
                           GL_RESID_SHARD_ADDR + (i * R + r) * 64u, 64u);
        }
    }
    sync_chip();

    // 2. Run 5 DFlash2 layers
    for (uint32_t dl = 0u; dl < df.num_layers; ++dl) {
        const volatile GlDflashLayerDesc &DL = df.layers[dl];

        // input_layernorm -> attention_conv.prepare -> self_attn -> o_proj -> attention_conv.finish + resid
        sharded_rmsnorm((const float *)GL_RESID_SHARD_ADDR, DL.norm_in_dram, 1e-5f, m_rows, R, false, true,
                        (float *)(GL_RESID_SHARD_ADDR + 0x800u));
        dflash_conv_prepare(DL.attn_conv_proj_dram, DL.attn_conv_base_dram, DL.conv_sb, DL.attn_fmt, m_rows, R);
        dflash_run_attention(DL, dl, m_rows, R, ctx_len);
        run_mvmul_range(DL.o_proj_dram, d0, d1, GL_Q_DIM >> 4, DL.o_sb, DL.attn_fmt, R);
        dflash_conv_finish_add(DL.attn_conv_base_dram, m_rows, R);
        sync_chip();

        // post_attention_layernorm -> mlp_conv.prepare -> mlp_gu + SwiGLU -> mlp_down -> mlp_conv.finish + resid
        sharded_rmsnorm((const float *)GL_RESID_SHARD_ADDR, DL.norm_post_attn_dram, 1e-5f, m_rows, R, false, true,
                        (float *)(GL_RESID_SHARD_ADDR + 0x800u));
        dflash_conv_prepare(DL.mlp_conv_proj_dram, DL.mlp_conv_base_dram, DL.conv_sb, DL.attn_fmt, m_rows, R);

        uint32_t p0 = 0u, p1 = 0u;
        my_bank_range(GL_INTER_SPB, p0, p1);
        run_mvmul_range(DL.mlp_gu_dram, p0 * 2u, p1 * 2u, GL_DIM >> 4, DL.gu_sb, DL.mlp_fmt, R);
        sync_chip();

        constexpr uint32_t x_tile_bytes = 256u; // R == 8
        run_local_vec(GL_VEC_SWIGLU_BF16, p1 - p0, 8u, GL_LOCAL_OUT_ADDR, GL_LOCAL_OUT_ADDR + 512u,
                      GL_QKV_L1_ADDR, 1024u, 1024u, 256u);
        if (m_rows < 8u) {
            for (uint32_t pi = 0u; pi < (p1 - p0); ++pi) {
                auto *z = (uint32_t *)(GL_QKV_L1_ADDR + pi * 256u + m_rows * 32u);
                const uint32_t nw = (8u - m_rows) * 8u;
                for (uint32_t k = 0u; k < nw; ++k) z[k] = 0u;
            }
        }
        FENCE();
        for (uint32_t pi = 0u; pi < (p1 - p0); ++pi) {
            const uint32_t g = ch + 8u * (p0 + pi);
            noc0_write_nb(c.lead_noc0, GL_X_ACT_ADDR + g * x_tile_bytes, GL_QKV_L1_ADDR + pi * x_tile_bytes,
                          x_tile_bytes);
        }
        noc0_wait_writes();
        sync_chip();
        if (rank == 0u) {
            noc0_mcast_all(GL_X_ACT_ADDR, GL_X_ACT_ADDR, GL_INTER_STRIPS * x_tile_bytes, false);
        }
        sync_chip();

        run_mvmul_range(DL.mlp_down_dram, d0, d1, GL_INTER >> 4, DL.down_sb, DL.mlp_fmt, R);
        dflash_conv_finish_add(DL.mlp_conv_base_dram, m_rows, R);
        sync_chip();
    }

    // 3. Final drafter norm -> save FP32 h_out to GL_DSCR_X_IN + build X_ACT for shared target lm_head
    sharded_rmsnorm((const float *)GL_RESID_SHARD_ADDR, df.norm_dram, 1e-5f, m_rows, R, false, true,
                    (float *)(GL_RESID_SHARD_ADDR + 0x800u));
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            noc1_write_nb(c.dram0_noc1,
                          c.scratch_dram_addr + GL_DSCR_X_IN + (r * GL_DIM + g * 16u) * 4u,
                          GL_RESID_SHARD_ADDR + 0x800u + (i * R + r) * 64u, 64u, wr_issued, 0u);
        }
    }
    noc1_wait_writes(wr_issued);
    sync_chip();

    // 4. Shared Target LM Head + per-core top-16 extraction for draft rows r = 1..m_rows-1
    if ((cmd.flags & 2u) != 0u) {
        uint32_t v0 = 0u, v1 = 0u;
        my_bank_range(GL_VOCAB_SPB, v0, v1);
        const bool dump_logits_df = (cmd.flags & 4u) != 0u;
        const bool use_b4_df = (!dump_logits_df && c.lmhead_bfp4_dram != 0u);
        run_mvmul_range(use_b4_df ? c.lmhead_bfp4_dram : c.lmhead_dram, v0, v1, GL_DIM >> 4,
                        use_b4_df ? (GL_DIM * 9u) : c.lmhead_sb,
                        use_b4_df ? GL_WFMT_BFP4 : c.lmhead_fmt, R);

        constexpr uint32_t kDraftRows = GL_MAX_M - 1u; // 7
        auto *top16 = (GlTop16Entry *)GL_QKV_L1_ADDR; // [7][16] = 896 B
        float min_val[kDraftRows];
        uint32_t min_idx[kDraftRows];
        for (uint32_t dr = 0u; dr < kDraftRows; ++dr) {
            min_val[dr] = -1e30f;
            min_idx[dr] = 0u;
            for (uint32_t k = 0u; k < GL_DFLASH_TOP_K; ++k) {
                top16[dr * GL_DFLASH_TOP_K + k].id = 0u;
                top16[dr * GL_DFLASH_TOP_K + k].val = -1e30f;
            }
        }

        const bool dump_logits = (cmd.flags & 4u) != 0u;
        for (uint32_t i = 0u; i < (v1 - v0); ++i) {
            const uint32_t g = ch + 8u * (v0 + i);
            const uint32_t tok_base = g * 16u;
            auto *strip_p = (float *)(GL_LOCAL_OUT_ADDR + i * R * 64u);
            for (uint32_t r = 1u; r < m_rows; ++r) {
                const uint32_t dr = r - 1u;
                float *rp = strip_p + r * 16u;
                GlTop16Entry *row_top = top16 + dr * GL_DFLASH_TOP_K;
                if (dump_logits) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t tid = tok_base + k;
                        if (tid < GL_VOCAB_SIZE) {
                            const float capped = kLogitSoftcap * gl_rv::fast_tanh(rp[k] * kLogitPreScale);
                            rp[k] = capped;
                            if (capped > min_val[dr]) {
                                row_top[min_idx[dr]].id = tid;
                                row_top[min_idx[dr]].val = capped;
                                float mv = row_top[0].val;
                                uint32_t mi = 0u;
                                for (uint32_t j = 1u; j < GL_DFLASH_TOP_K; ++j) {
                                    if (row_top[j].val < mv) {
                                        mv = row_top[j].val;
                                        mi = j;
                                    }
                                }
                                min_val[dr] = mv;
                                min_idx[dr] = mi;
                            }
                        } else {
                            rp[k] = -1e30f;
                        }
                    }
                    if (tok_base < GL_VOCAB_SIZE) {
                        noc1_write_sync(c.dram0_noc1,
                                        c.scratch_dram_addr + GL_DSCR_LOGITS + (r * GL_VOCAB_PADDED + tok_base) * 4u,
                                        uint32_t(rp), 64u, 0u);
                    }
                } else {
                    // Strictly monotonic softcap: rank top-16 on raw FP32 logits, apply tanh only to the 16 winners!
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t tid = tok_base + k;
                        if (tid < GL_VOCAB_SIZE && rp[k] > min_val[dr]) {
                            row_top[min_idx[dr]].id = tid;
                            row_top[min_idx[dr]].val = rp[k];
                            float mv = row_top[0].val;
                            uint32_t mi = 0u;
                            for (uint32_t j = 1u; j < GL_DFLASH_TOP_K; ++j) {
                                if (row_top[j].val < mv) {
                                    mv = row_top[j].val;
                                    mi = j;
                                }
                            }
                            min_val[dr] = mv;
                            min_idx[dr] = mi;
                        }
                    }
                }
            }
        }
        if (!dump_logits) {
            for (uint32_t dr = 0u; dr < kDraftRows; ++dr) {
                GlTop16Entry *row_top = top16 + dr * GL_DFLASH_TOP_K;
                for (uint32_t j = 0u; j < GL_DFLASH_TOP_K; ++j) {
                    if (row_top[j].val > -1e29f) {
                        row_top[j].val = kLogitSoftcap * gl_rv::fast_tanh(row_top[j].val * kLogitPreScale);
                    }
                }
            }
        }
        FENCE();
        const uint32_t per_core_bytes = kDraftRows * GL_DFLASH_TOP_K * sizeof(GlTop16Entry); // 896 B (16B-aligned!)
        noc1_write_sync(c.dram0_noc1, c.scratch_dram_addr + GL_DSCR_TOP_OUT + rank * per_core_bytes,
                        GL_QKV_L1_ADDR, per_core_bytes, 0u);
        sync_chip();
    }
}

// ---- 64-Token Tensix FPU Chunked Prefill Engine (GL_CMD_PREFILL_64) ----
// Streams each weight chunk ONCE across up to 8 sub-batches of 8 rows (64 tokens) -> 8x weight reuse!
// Also runs 64-query FPU FlashAttention loading each 64-token KV block ONCE across all 64 queries!

constexpr uint32_t kPf64TempOutL1  = GL_W_RING_ADDR + 0x28000u; // 96 KiB: partial FP32 out for K-chunk > 0
constexpr uint32_t kPf64RedL1      = GL_W_RING_ADDR + 0x40000u; // 32 KiB: 120 x 256 B sum_sq reduce
constexpr uint32_t kPf64InvRmsL1   = GL_W_RING_ADDR + 0x48000u; // 256 B : broadcast inv_rms[64]
constexpr uint32_t kPf64ResidL1    = GL_W_RING_ADDR + 0x80000u; // 16 KiB: persistent [n_dim<=4][NB<=8][8][16] FP32
constexpr uint32_t kPf64PtL1       = GL_W_RING_ADDR + 0x88000u; //  4 KiB: persistent pt[2048] across all 52L!
constexpr uint32_t kPf64RopeCosL1  = GL_W_RING_ADDR + 0x8A000u; // 16 KiB: persistent cos[64][64] across all 52L!
constexpr uint32_t kPf64RopeSinL1  = GL_W_RING_ADDR + 0x8E000u; // 16 KiB: persistent sin[64][64] across all 52L!
constexpr uint32_t kPf64XReadyL1   = GL_X_ACT_ADDR  + 0x4FC00u; // 128 B : per-rect-leader X-ready flags (0x087C00)

static void pf64_allreduce_inv_rms(uint32_t kSsTmpL1, float eps, uint32_t C) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t ch = c.dram_bank;
    if (c.num_cores == 120u) {
        noc0_write_sync(c.all_coords[ch], kPf64RedL1 + c.bank_sub * 256u, kSsTmpL1, 256u);
        sync_chip();
        if (c.bank_sub == 0u) {
            run_local_vec(GL_VEC_REDUCE_SUM, c.bank_workers, 4u, kPf64RedL1, 0u, kSsTmpL1, 256u, 0u, 0u);
            FENCE();
            noc0_write_sync(c.lead_noc0, kPf64RedL1 + (16u + ch) * 256u, kSsTmpL1, 256u);
        }
        sync_chip();
        if (c.core_rank == 0u) {
            run_local_vec(GL_VEC_REDUCE_RSQRT, 8u, 4u, kPf64RedL1 + 16u * 256u, gl_rv::f32_bits(kInvDim),
                          kPf64InvRmsL1, 256u, gl_rv::f32_bits(eps), 0u);
            FENCE();
            noc0_mcast_all(kPf64InvRmsL1, kPf64InvRmsL1, 256u, false);
        }
        sync_chip();
    } else {
        noc0_write_sync(c.lead_noc0, kPf64RedL1 + c.core_rank * 256u, kSsTmpL1, 256u);
        sync_chip();
        if (c.core_rank == 0u) {
            auto *inv_out = (float *)kPf64InvRmsL1;
            for (uint32_t r = 0u; r < C; ++r) {
                float tot = 0.0f;
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                    tot += ((const float *)(kPf64RedL1 + cr * 256u))[r];
                }
                inv_out[r] = gl_rv::fast_rsqrt(tot * kInvDim + eps);
            }
            FENCE();
            noc0_mcast_all(kPf64InvRmsL1, kPf64InvRmsL1, 256u, false);
        }
        sync_chip();
    }
}

static void pf64_rmsnorm(const float *src_base, uint32_t norm_dram_addr, float eps, uint32_t C, uint32_t NB,
                         bool add_to_resid, bool write_pf_act) {
    const volatile GlDecCfg &c = cfg_ro();
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_mine = d1 - d0;
    const uint32_t ch = c.dram_bank;

    // Launch non-blocking pipelined norm weight reads (<=4 reads on tag 4u) overlapped with SUMSQ + all-reduce!
    auto *nw = (float *)GL_NORM_SHARD_ADDR;
    uint32_t nw_rd_target = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, norm_dram_addr + g * 64u, GL_NORM_SHARD_ADDR + i * 64u, 64u, 4u, 0u);
        ++nw_rd_target;
    }

    constexpr uint32_t kIrBcastL1  = GL_QKV_L1_ADDR + 0x2000u; // 4 KiB
    constexpr uint32_t kWQuadL1    = GL_QKV_L1_ADDR + 0x3000u; // 1 KiB
    constexpr uint32_t kSsTmpL1    = GL_QKV_L1_ADDR + 0x3800u; // 256 B
    const uint32_t n_rows = NB * 8u;

    auto *ss_tmp = (float *)kSsTmpL1;
    for (uint32_t r = 0u; r < 64u; ++r) ss_tmp[r] = 0.0f;
    if (n_mine > 0u && n_mine <= 4u) {
        run_local_vec(GL_VEC_SUMSQ_16, n_mine, n_rows, uint32_t(src_base), 0u, kIrBcastL1, n_rows * 64u, 0u, 0u);
        const auto *so = (const float *)kIrBcastL1;
        for (uint32_t r = 0u; r < C; ++r) {
            ss_tmp[r] = so[r * 16u];
        }
    }
    FENCE();
    pf64_allreduce_inv_rms(kSsTmpL1, eps, C);
    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - nw_rd_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
        }
        FENCE();
    }

    // Pure integer broadcasts of inv_rms[0..n_rows-1] and nw[0..n_mine-1] (ZERO soft-float!)
    auto *ir_u32 = (uint32_t *)kIrBcastL1;
    const auto *ir_src = (const uint32_t *)kPf64InvRmsL1;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint32_t v = (r < C) ? ir_src[r] : 0u;
        uint32_t *dst = ir_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = v;
    }
    auto *wq_u32 = (uint32_t *)kWQuadL1;
    const auto *nw_u32 = (const uint32_t *)nw;
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t *ws = nw_u32 + i * 16u;
        for (uint32_t cp = 0u; cp < 4u; ++cp) {
            uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
        }
    }
    FENCE();

    if (add_to_resid && n_mine > 0u) {
        run_local_vec(GL_VEC_RMS_RESID, n_mine, n_rows, uint32_t(src_base), kIrBcastL1, kPf64ResidL1,
                      n_rows * 64u, kWQuadL1, n_rows * 64u);
    }

    if (write_pf_act) {
        const uint32_t strip_bf16_bytes = NB * 256u;
        if (n_mine > 0u) {
            run_local_vec(GL_VEC_RMS_BF16, n_mine, n_rows, uint32_t(src_base), kIrBcastL1, GL_QKV_L1_ADDR,
                          n_rows * 64u, kWQuadL1, strip_bf16_bytes);
            if (C < n_rows) {
                for (uint32_t i = 0u; i < n_mine; ++i) {
                    auto *z = (uint32_t *)(GL_QKV_L1_ADDR + i * strip_bf16_bytes + C * 32u);
                    const uint32_t nzw = (n_rows - C) * 8u;
                    for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
                }
            }
            FENCE();
        }
        // Write normalized BF16 tiles to 8-bank-striped GL_DSCR_PF_ACT (128-tile K-chunks matching GLQ packing!)
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            const uint32_t kc = g >> 7;
            const uint32_t lt = g & 127u;
            const uint32_t first_t = kc * 128u;
            const uint32_t ct = (GL_DIM_STRIPS - first_t < 128u) ? (GL_DIM_STRIPS - first_t) : 128u;
            const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
            const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
            const uint32_t strip_l1 = GL_QKV_L1_ADDR + i * strip_bf16_bytes;
            for (uint32_t nb = 0u; nb < NB; ++nb) {
                noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, strip_l1 + nb * 256u, 256u, wr_issued,
                              kc & 3u);
            }
        }
        noc1_wait_writes(wr_issued);
        sync_chip();
    }
}

// Fused (post_norm + resid_add + sumsq) -> (next_norm -> BF16 GL_DSCR_PF_ACT) for B=9..32!
// Eliminates 104 SUMSQ launches + 104 sync_chip() barriers per 52-layer step!
static void pf64_rmsnorm_pair(const float *src_base, uint32_t post_norm_dram, float post_eps,
                              uint32_t next_norm_dram, float next_eps, uint32_t C, uint32_t NB) {
    const volatile GlDecCfg &c = cfg_ro();
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_mine = d1 - d0;
    const uint32_t ch = c.dram_bank;
    const bool has_next = (next_norm_dram != 0u);
    const uint32_t n_rows = NB * 8u;

    constexpr uint32_t kIrBcastL1 = GL_QKV_L1_ADDR + 0x2000u; // 4 KiB
    constexpr uint32_t kWQuadL1   = GL_QKV_L1_ADDR + 0x3000u; // 1 KiB
    constexpr uint32_t kSsTmpL1   = GL_QKV_L1_ADDR + 0x3800u; // 256 B

    // Phase 1: Async prefetch post_norm_w overlapped with SUMSQ + 8-bank SFPU allreduce
    uint32_t nw_rd_target = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, post_norm_dram + g * 64u, GL_NORM_SHARD_ADDR + i * 64u, 64u, 4u, 0u);
        ++nw_rd_target;
    }
    auto *ss_tmp = (float *)kSsTmpL1;
    for (uint32_t r = 0u; r < 64u; ++r) ss_tmp[r] = 0.0f;
    if (n_mine > 0u && n_mine <= 4u) {
        run_local_vec(GL_VEC_SUMSQ_16, n_mine, n_rows, uint32_t(src_base), 0u, kIrBcastL1, n_rows * 64u, 0u, 0u);
        const auto *so = (const float *)kIrBcastL1;
        for (uint32_t r = 0u; r < C; ++r) ss_tmp[r] = so[r * 16u];
    }
    FENCE();
    pf64_allreduce_inv_rms(kSsTmpL1, post_eps, C);
    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - nw_rd_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
        }
        FENCE();
    }

    auto *wq_u32 = (uint32_t *)kWQuadL1;
    const auto *nw_u32 = (const uint32_t *)GL_NORM_SHARD_ADDR;
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t *ws = nw_u32 + i * 16u;
        for (uint32_t cp = 0u; cp < 4u; ++cp) {
            uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
        }
    }
    uint32_t next_nw_target = PHYS_RD32(kNoc0RdResp);
    if (has_next && n_mine > 0u) {
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            noc0_read_raw(c.dram0_noc0, next_norm_dram + g * 64u, GL_NORM_SHARD_ADDR + 0x100u + i * 64u, 64u, 4u, 0u);
            ++next_nw_target;
        }
    }

    auto *ir_u32 = (uint32_t *)kIrBcastL1;
    const auto *ir_src = (const uint32_t *)kPf64InvRmsL1;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint32_t v = (r < C) ? ir_src[r] : 0u;
        uint32_t *dst = ir_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = v;
    }
    FENCE();

    // Phase 2: Fused resid_new = resid + src*ir*w AND sum_sq(resid_new) in ONE SFPU pass!
    if (has_next) {
        for (uint32_t r = 0u; r < 64u; ++r) ss_tmp[r] = 0.0f;
    }
    if (n_mine > 0u) {
        if (has_next) {
            volatile GlMailbox &m = mb();
            m.w_base_l1 = kPf64ResidL1;
            m.out_base_l1 = kIrBcastL1;
            run_local_vec(GL_VEC_RMS_RESID_SUMSQ, n_mine, n_rows, uint32_t(src_base), kIrBcastL1, kPf64ResidL1,
                          n_rows * 64u, kWQuadL1, n_rows * 64u);
            const auto *so = (const float *)kIrBcastL1;
            for (uint32_t r = 0u; r < C; ++r) ss_tmp[r] = so[r * 16u];
        } else {
            run_local_vec(GL_VEC_RMS_RESID, n_mine, n_rows, uint32_t(src_base), kIrBcastL1, kPf64ResidL1,
                          n_rows * 64u, kWQuadL1, n_rows * 64u);
        }
    }
    if (!has_next) {
        return;
    }

    // Phase 3: 8-bank SFPU allreduce for next_norm -> RMS_BF16 -> 8-bank GL_DSCR_PF_ACT!
    FENCE();
    pf64_allreduce_inv_rms(kSsTmpL1, next_eps, C);
    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - next_nw_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
        }
        FENCE();
        const auto *nw2_u32 = (const uint32_t *)(GL_NORM_SHARD_ADDR + 0x100u);
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t *ws = nw2_u32 + i * 16u;
            for (uint32_t cp = 0u; cp < 4u; ++cp) {
                uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
            }
        }
    }
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint32_t v = (r < C) ? ir_src[r] : 0u;
        uint32_t *dst = ir_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = v;
    }
    FENCE();
    const uint32_t strip_bf16_bytes = NB * 256u;
    if (n_mine > 0u) {
        run_local_vec(GL_VEC_RMS_BF16, n_mine, n_rows, kPf64ResidL1, kIrBcastL1, GL_QKV_L1_ADDR, n_rows * 64u,
                      kWQuadL1, strip_bf16_bytes);
        if (C < n_rows) {
            for (uint32_t i = 0u; i < n_mine; ++i) {
                auto *z = (uint32_t *)(GL_QKV_L1_ADDR + i * strip_bf16_bytes + C * 32u);
                const uint32_t nzw = (n_rows - C) * 8u;
                for (uint32_t k = 0u; k < nzw; ++k) z[k] = 0u;
            }
        }
        FENCE();
    }
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        const uint32_t kc = g >> 7;
        const uint32_t lt = g & 127u;
        const uint32_t first_t = kc * 128u;
        const uint32_t ct = (GL_DIM_STRIPS - first_t < 128u) ? (GL_DIM_STRIPS - first_t) : 128u;
        const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
        const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
        const uint32_t strip_l1 = GL_QKV_L1_ADDR + i * strip_bf16_bytes;
        for (uint32_t nb = 0u; nb < NB; ++nb) {
            noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, strip_l1 + nb * 256u, 256u, wr_issued,
                          kc & 3u);
        }
    }
    noc1_wait_writes(wr_issued);
    sync_chip();
}

// Stream K-chunked weights ONCE across all NB<=4 sub-batches (up to 32 tokens) -> FP32 result in GL_LOCAL_OUT_ADDR!
// Uses double-buffered X_buf0 (0x038000) / X_buf1 (0x058000) + 4-rect dual-NOC mcast so X[kc+1] overlaps with FPU!
constexpr uint32_t kRectDoneL1   = 0x157200u; // 1,920 B: lock-free per-rect X-buf release flags (120 x 16 B, ends 0x157980)
constexpr uint32_t kRectDoneTxL1 = 0x157980u; // 128 B  : 4 x 32 B tx scratch (ends 0x157A00 < 0x158000)
static uint32_t g_rect_done_ep = 0u;

static void pf64_mvmul_kchunked(uint32_t bank_dram_base, uint32_t s0, uint32_t s1, uint32_t total_k_tiles,
                                uint32_t strip_bytes, uint32_t wfmt, uint32_t NB) {
    const volatile GlDecCfg &c = cfg_ro();
    volatile GlMailbox &m = mb();
    const uint32_t n_strips = (s1 > s0) ? (s1 - s0) : 0u;
    const uint32_t tile_bytes = (wfmt == GL_WFMT_BFP4 || wfmt == GL_WFMT_BFP4_NT) ? 144u : 272u;
    const uint32_t vc = c.bank_sub & 3u;
    const uint32_t src_coord = c.dram_noc0;
    const uint32_t n_chunks = (total_k_tiles + 127u) >> 7;

    const uint32_t my_x = g_my_noc0 & 63u;
    const uint32_t my_y = (g_my_noc0 >> 6) & 63u;
    uint32_t rx0 = 0u, ry0 = 0u, rx1 = 0u, ry1 = 0u;
    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1], x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        if (my_x >= x0 && my_x <= x1 && my_y >= y0 && my_y <= y1) {
            rx0 = x0; ry0 = y0; rx1 = x1; ry1 = y1;
            break;
        }
    }
    const bool rect_multi = !(rx0 == rx1 && ry0 == ry1);
    const bool am_tl = (my_x == rx0 && my_y == ry0);
    const bool am_br = (my_x == rx1 && my_y == ry1);
    const uint32_t rect_noc0 = rx1 | (ry1 << 6) | (rx0 << 12) | (ry0 << 18);
    const uint32_t rect_noc1 = rx0 | (ry0 << 6) | (rx1 << 12) | (ry1 << 18);
    const uint32_t rect_w = rx1 - rx0 + 1u;
    const uint32_t rect_h = ry1 - ry0 + 1u;
    const uint32_t rect_n = rect_w * rect_h;
    const uint32_t local_idx = (my_y - ry0) * rect_w + (my_x - rx0);
    const uint32_t tl_coord = rx0 | (ry0 << 6);
    const uint32_t br_coord = rx1 | (ry1 << 6);
    // Double-buffered 128-tile X chunks: NB<=4 fits both in GL_X_ACT_ADDR (2x128 KiB);
    // NB=5..8 uses GL_X_ACT_ADDR (256 KiB) + unused GL_W_RING_ADDR+0x30000..0x70000 (256 KiB, disjoint from W_RING 0..0x24000 & kPf64ResidL1 0x80000)!
    const uint32_t kXBufs[2] = {
        GL_X_ACT_ADDR,
        (NB > 4u) ? (GL_W_RING_ADDR + 0x30000u) : (GL_X_ACT_ADDR + 0x20000u),
    };

    auto load_mcast_x = [&](uint32_t kc, uint32_t buf_idx, uint32_t x_ep) {
        const uint32_t first_t = kc << 7;
        const uint32_t ct = (total_k_tiles - first_t < 128u) ? (total_k_tiles - first_t) : 128u;
        const uint32_t x_chunk_bytes = NB * ct * 256u;
        const uint32_t half_bytes = x_chunk_bytes >> 1;
        const uint32_t dram_addr = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
        const uint32_t dram_noc0 = c.dram_ch_noc0[kc & 7u];
        const uint32_t x_buf = kXBufs[buf_idx];
        const uint32_t flag_base = kPf64XReadyL1 + buf_idx * 32u;
        if (am_tl) {
            noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, dram_noc0, dram_addr, x_buf, half_bytes);
            volatile uint32_t *fp = (volatile uint32_t *)flag_base;
            fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
            FENCE();
            if (rect_multi) noc_mcast_rect_16(kNoc0, rect_noc0, flag_base);
        }
        if (am_br) {
            noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, dram_noc0, dram_addr + half_bytes,
                                    x_buf + half_bytes, x_chunk_bytes - half_bytes);
            volatile uint32_t *fp = (volatile uint32_t *)(flag_base + 16u);
            fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
            FENCE();
            if (rect_multi) noc_mcast_rect_16(kNoc1, rect_noc1, flag_base + 16u);
        }
    };

    auto wait_x_buf = [&](uint32_t buf_idx, uint32_t x_ep) {
        const uint32_t flag_base = kPf64XReadyL1 + buf_idx * 32u;
        for (uint32_t side = 0u; side < 2u; ++side) {
            volatile uint32_t *fp = (volatile uint32_t *)(flag_base + side * 16u);
            while (*fp < x_ep) {
                FENCE();
            }
        }
        FENCE();
    };

    uint32_t cur_buf = 0u;
    uint32_t cur_ep = ++g_x_ready_ep;
    load_mcast_x(0u, cur_buf, cur_ep);

    uint32_t prev_done_ep = 0u;
    uint32_t wr1_done_cnt = PHYS_RD32(kNoc1WrAck);
    bool any_done_sent = false;
    for (uint32_t kc = 0u; kc < n_chunks; ++kc) {
        const uint32_t first_t = kc << 7;
        const uint32_t ct = (total_k_tiles - first_t < 128u) ? (total_k_tiles - first_t) : 128u;
        const uint32_t w_chunk_bytes = ct * tile_bytes;
        const uint32_t stride = (w_chunk_bytes + 4095u) & ~4095u; // <= 36 KiB
        const uint32_t ring_slots = 4u;                           // <= 144 KiB (0x00000..0x24000)
        const uint32_t max_in = (w_chunk_bytes > 20480u) ? 2u : 3u;

        // Non-leader cores (112/120) prefetch first weight strips while rect leaders finish loading X[kc]!
        uint32_t issued = 0u, landed = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t slot_rd_target[4]{};
        uint32_t iss_slot = 0u, lnd_slot = 0u;
        if (n_strips > 0u && !am_tl && !am_br) {
            const uint32_t pref = (n_strips < max_in) ? n_strips : max_in;
            while (issued < pref) {
                const uint32_t ls = s0 + issued;
                noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes + first_t * tile_bytes,
                                  GL_W_RING_ADDR + iss_slot * stride, w_chunk_bytes, iss_slot, vc, rd_issued);
                slot_rd_target[iss_slot] = rd_issued;
                if (++iss_slot == ring_slots) iss_slot = 0u;
                ++issued;
            }
        }

        wait_x_buf(cur_buf, cur_ep);

        uint32_t seq = 0u;
        if (n_strips > 0u) {
            setup_mvmul_cfg(wfmt, 8u);
            m.cmd = GL_WCMD_MVMUL;
            m.num_strips = n_strips;
            m.k_tiles = ct;
            m.wfmt = wfmt;
            m.num_rows = 8u;
            m.w_ring_slots = ring_slots;
            m.w_ring_stride = stride;
            m.out_base_l1 = GL_LOCAL_OUT_ADDR;
            m.out_stride = 8u * 64u;
            m.x_act_addr = kXBufs[cur_buf];
            m.w_base_l1 = GL_W_RING_ADDR;
            m.num_sub = NB;
            m.x_sub_stride = ct * 256u;
            m.pack_l1_acc = (kc > 0u) ? 1u : 0u;
            m.w_ready = 0u;
            m.w_free = 0u;
            m.out_ready = 0u;
            FENCE();
            seq = ++g_worker_seq;
            m.go = seq;
            FENCE();

            while (landed < n_strips) {
                while (issued < n_strips && (issued - landed) < max_in &&
                       (issued < ring_slots || m.w_free > (issued - ring_slots))) {
                    const uint32_t ls = s0 + issued;
                    noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes + first_t * tile_bytes,
                                      GL_W_RING_ADDR + iss_slot * stride, w_chunk_bytes, iss_slot, vc, rd_issued);
                    slot_rd_target[iss_slot] = rd_issued;
                    if (++iss_slot == ring_slots) iss_slot = 0u;
                    ++issued;
                }
                while (landed < issued) {
                    if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lnd_slot]) < 0 ||
                        !noc_id_idle(kNoc0, lnd_slot)) {
                        break;
                    }
                    ++landed;
                    m.w_ready = landed;
                    FENCE();
                    if (++lnd_slot == ring_slots) lnd_slot = 0u;
                }
            }
        }

        // Overlap X[kc+1] load+mcast into opposite buffer while TRISCs finish computing W[kc]!
        const uint32_t nxt_buf = cur_buf ^ 1u;
        uint32_t nxt_ep = 0u;
        if (kc + 1u < n_chunks) {
            if (kc >= 1u && rect_multi && (am_tl || am_br)) {
                for (uint32_t i = 0u; i < rect_n; ++i) {
                    volatile uint32_t *rp = (volatile uint32_t *)(kRectDoneL1 + i * 16u);
                    while (*rp < prev_done_ep) {
                        FENCE();
                    }
                }
                FENCE();
            }
            nxt_ep = ++g_x_ready_ep;
            load_mcast_x(kc + 1u, nxt_buf, nxt_ep);
        }

        if (n_strips > 0u) {
            for (uint32_t r = 1u; r <= 4u; ++r) {
                while (m.done[r] != seq) {
                    FENCE();
                }
            }
            FENCE();
        }
        if (kc + 2u < n_chunks) {
            const uint32_t done_ep = ++g_rect_done_ep;
            if (rect_multi) {
                const uint32_t tx_base = kRectDoneTxL1 + (done_ep & 3u) * 32u;
                if (am_tl) {
                    ((volatile uint32_t *)(kRectDoneL1 + local_idx * 16u))[0] = done_ep;
                } else {
                    volatile uint32_t *tx = (volatile uint32_t *)tx_base;
                    tx[0] = done_ep; tx[1] = 0u; tx[2] = 0u; tx[3] = 0u;
                    FENCE();
                    noc0_write_nb(tl_coord, kRectDoneL1 + local_idx * 16u, tx_base, 16u);
                }
                if (am_br) {
                    ((volatile uint32_t *)(kRectDoneL1 + local_idx * 16u))[0] = done_ep;
                } else {
                    volatile uint32_t *tx = (volatile uint32_t *)(tx_base + 16u);
                    tx[0] = done_ep; tx[1] = 0u; tx[2] = 0u; tx[3] = 0u;
                    FENCE();
                    noc1_write_nb(br_coord, kRectDoneL1 + local_idx * 16u, tx_base + 16u, 16u, wr1_done_cnt, 0u);
                }
                any_done_sent = true;
            }
            prev_done_ep = done_ep;
        }
        cur_buf = nxt_buf;
        cur_ep = nxt_ep;
    }
    if (any_done_sent) {
        if (!am_tl) noc0_wait_writes();
        if (!am_br) noc1_wait_writes(wr1_done_cnt);
    }
    sync_chip();
}

// Query-Split (my_nb <= 3 -> <= 24 queries) Tensix FPU + SFPU FlashAttention over one 64-token KV block!
// Query-Split (my_nb <= 3 -> <= 24 queries) ZERO-PACKING Tensix FPU + SFPU FlashAttention on pre-tiled KV!
// On unmasked past blocks (~94% of blocks at 4K), runs 100% on Tensix FPU+SFPU with ZERO BRISC score scan!
[[gnu::noinline, gnu::noclone]] static void pf64_fa_scan_block_fpu(uint32_t q_tiled_l1, uint32_t k_tiled_l1,
                                                                          uint32_t v_tiled_l1, uint32_t nt,
                                                                          uint32_t cur_pos, uint32_t my_C,
                                                                          uint32_t my_nb, uint32_t my_start_pos,
                                                                          uint32_t is_global, uint32_t o_acc_l1,
                                                                          uint32_t ml_state_l1,
                                                                          bool has_prior_valid = false,
                                                                          bool q_is_mt = false) {
    // Disjoint FA scratch inside [0x06C000..0x076000) (preserves H<=8 qkvg at [0x0FC000..0x14C000)!):
    constexpr uint32_t kSMatL1    = 0x06C000u; // 12 KiB: S_f32[n_kstrips<=4][my_nb<=3][8][16]
    constexpr uint32_t kPTiledL1  = 0x06F000u; //  4 KiB: P_tiled_bf16[my_nb<=3][4][8][16]
    constexpr uint32_t kOMatL1    = 0x070000u; // 16 KiB: O_blk_f32[8][my_nb<=3][8][16]
    constexpr uint32_t kBcastL1   = 0x074000u; //  4 KiB: m_bcast / alpha_bcast [my_nb<=3][8][16] FP32
    constexpr uint32_t kLblkL1    = 0x075000u; //  4 KiB: l_blk_out [my_nb<=3][8][16] FP32

    const uint32_t my_rows = my_nb * 8u;
    const uint32_t n_kstrips = (nt + 15u) >> 4;
    if (nt < 64u) {
        zero_tiled_kv_tail(k_tiled_l1, v_tiled_l1, nt, is_global);
    }

    // 1. Direct Tensix FPU S = Q @ K_tiled^T (All-BFP8 HiFi2; Multi-Tile zero-copy when q_is_mt!)
    if (q_is_mt) {
        volatile GlMailbox &m = mb();
        setup_mvmul_cfg(GL_WFMT_BFP8, 16u, false);
        m.cmd = GL_WCMD_MVMUL_MT;
        m.num_strips = n_kstrips;
        m.k_tiles = 8u;
        m.wfmt = GL_WFMT_BFP8;
        m.num_rows = 16u;
        m.w_ring_slots = 4u;
        m.w_ring_stride = 2176u;
        m.out_base_l1 = kSMatL1;
        m.out_stride = 512u;
        m.x_act_addr = q_tiled_l1;
        m.w_base_l1 = k_tiled_l1;
        m.num_sub = my_nb;
        m.x_sub_stride = 8u * 256u;
        m.vec_mode = 2u; // compact BF16 u1_stride = my_nb * 128
        m.pack_l1_acc = 0u;
        m.w_ready = n_kstrips;
        m.w_free = 0u;
        m.out_ready = 0u;
        FENCE();
        const uint32_t seq = ++g_worker_seq;
        m.go = seq;
        FENCE();
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) {
                FENCE();
            }
        }
        g_mvmul_cfg_key = 0xFFFFFFFFu;
        FENCE();
    } else {
        run_local_bf16_matmul(k_tiled_l1, q_tiled_l1, kSMatL1, n_kstrips, 8u, 2176u, GL_WFMT_BFP8, my_nb, 8u * 256u);
    }

    const uint32_t max_r_seq = my_start_pos + my_C;
    const uint32_t max_r_win = (is_global != 0u || max_r_seq <= GL_SWA_WINDOW) ? 0u : (max_r_seq - GL_SWA_WINDOW);
    const bool all_unmasked =
        (nt == 64u && my_C == my_rows && cur_pos >= max_r_win && (cur_pos + 64u) <= (my_start_pos + 1u));
    const bool all_have_valid =
        (nt == 64u && my_C == my_rows &&
         (has_prior_valid || (cur_pos < (my_start_pos + 1u) && (cur_pos + 64u) > max_r_win)));

    if (all_unmasked || all_have_valid) {
        if (!all_unmasked) {
            // Diagonal / SWA-edge block where every row has >=1 valid key: mask invalid entries ONLY (zero scalar scan!)
            constexpr uint32_t kNegBigBits = 0xD01502F9u; // -1e10f
            auto *s_u32 = (uint32_t *)kSMatL1;
            for (uint32_t r = 0u; r < my_rows; ++r) {
                const uint32_t r_seq = my_start_pos + r + 1u;
                const uint32_t r_win = (is_global != 0u || r_seq <= GL_SWA_WINDOW) ? 0u : (r_seq - GL_SWA_WINDOW);
                const uint32_t t_lo = (r_win <= cur_pos) ? 0u : ((r_win >= cur_pos + 64u) ? 64u : (r_win - cur_pos));
                const uint32_t t_hi = (r_seq <= cur_pos) ? 0u : ((r_seq >= cur_pos + 64u) ? 64u : (r_seq - cur_pos));
                if (t_lo >= t_hi) {
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        uint32_t *sr = s_u32 + (ks * my_rows + r) * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) sr[k] = kNegBigBits;
                    }
                } else {
                    if (t_lo > 0u) {
                        for (uint32_t t = 0u; t < t_lo; ++t) {
                            s_u32[((t >> 4) * my_rows + r) * 16u + (t & 15u)] = kNegBigBits;
                        }
                    }
                    if (t_hi < 64u) {
                        for (uint32_t t = t_hi; t < 64u; ++t) {
                            s_u32[((t >> 4) * my_rows + r) * 16u + (t & 15u)] = kNegBigBits;
                        }
                    }
                }
            }
            FENCE();
        }
        // 100% Tensix FPU+SFPU fast path: ZERO BRISC score reads, ZERO soft-float, ZERO broadcasts!
        run_local_vec(GL_VEC_FA_SOFTMAX_AUTO_BF16, 4u, my_rows, kSMatL1, ml_state_l1, kPTiledL1,
                      0u, gl_rv::f32_bits(kAttnScale), 4u * 256u);
        run_local_bf16_matmul(v_tiled_l1, kPTiledL1, kOMatL1, 8u, 4u, 1088u, GL_WFMT_BFP8_NT, my_nb, 4u * 256u);
        run_local_vec(GL_VEC_O_ACCUM_F32, 8u, my_rows, o_acc_l1, kOMatL1, o_acc_l1, 0u, ml_state_l1 + 0x1000u, 0u);
        return;
    }

    // Masked path (diagonal / SWA boundary blocks only): read/update broadcast m_row & l_row in ml_state_l1!
    constexpr uint32_t kNegBigBits = 0xD01502F9u; // -1e10f
    constexpr uint32_t kPosBigBits = 0x501502F9u; // +1e10f
    auto *s_u32 = (uint32_t *)kSMatL1;
    auto *mb_u32 = (uint32_t *)kBcastL1;
    auto *m_state_u32 = (uint32_t *)ml_state_l1;
    auto *l_state_u32 = (uint32_t *)(ml_state_l1 + 0x0800u);
    auto *m_state_f32 = (float *)ml_state_l1;
    auto *l_state_f32 = (float *)(ml_state_l1 + 0x0800u);
    float row_alpha[24];
    bool any_valid = false;

    for (uint32_t r = 0u; r < my_rows; ++r) {
        uint32_t t_lo = 0u, t_hi = 0u;
        if (r < my_C) {
            const uint32_t r_seq = my_start_pos + r + 1u;
            const uint32_t r_win = (is_global != 0u || r_seq <= GL_SWA_WINDOW) ? 0u : (r_seq - GL_SWA_WINDOW);
            const uint32_t lo = (cur_pos > r_win) ? cur_pos : r_win;
            const uint32_t hi = ((cur_pos + nt) < r_seq) ? (cur_pos + nt) : r_seq;
            if (lo < hi) {
                t_lo = lo - cur_pos;
                t_hi = hi - cur_pos;
            }
        }
        uint32_t m_bits = kPosBigBits;
        if (t_lo >= t_hi) {
            row_alpha[r] = 1.0f;
            for (uint32_t ks = 0u; ks < n_kstrips; ++ks) {
                uint32_t *sr = s_u32 + (ks * my_rows + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) sr[k] = kNegBigBits;
            }
        } else {
            any_valid = true;
            int32_t best_ord = -0x7FFFFFFF;
            uint32_t best_u = kNegBigBits;
            for (uint32_t ks = 0u; ks < n_kstrips; ++ks) {
                const uint32_t t0 = ks * 16u;
                uint32_t *sr = s_u32 + (ks * my_rows + r) * 16u;
                if (t0 >= t_lo && (t0 + 16u) <= t_hi) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t u = sr[k];
                        const int32_t o = f32_ord_bits(u);
                        if (o > best_ord) { best_ord = o; best_u = u; }
                    }
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t t = t0 + k;
                        if (t < t_lo || t >= t_hi) {
                            sr[k] = kNegBigBits;
                        } else {
                            const uint32_t u = sr[k];
                            const int32_t o = f32_ord_bits(u);
                            if (o > best_ord) { best_ord = o; best_u = u; }
                        }
                    }
                }
            }
            const float m_old = m_state_f32[r * 16u];
            const float l_old = l_state_f32[r * 16u];
            const float m_blk = gl_rv::bits_f32(best_u) * kAttnScale;
            const float m_new = (m_blk > m_old) ? m_blk : m_old;
            row_alpha[r] = (l_old > 0.0f) ? gl_rv::fast_expf(m_old - m_new) : 0.0f;
            m_bits = gl_rv::f32_bits(m_new);
            uint32_t *msd = m_state_u32 + r * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) msd[k] = m_bits;
        }
        uint32_t *md = mb_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) md[k] = m_bits;
    }
    if (!any_valid) return;
    FENCE();

    // ONE 32-lane SFPU call: pack directly into P_tiled[my_nb][4][8][16] BF16 (ZERO BRISC transpose!)
    run_local_vec(GL_VEC_FA_SOFTMAX_BF16, n_kstrips, my_rows, kSMatL1, kBcastL1, kPTiledL1,
                  kLblkL1, gl_rv::f32_bits(kAttnScale), 4u * 256u);

    // Update broadcast l_state and alpha_bcast
    const auto *lb_f32 = (const float *)kLblkL1;
    for (uint32_t r = 0u; r < my_rows; ++r) {
        if (r < my_C) {
            const float l_new = l_state_f32[r * 16u] * row_alpha[r] + lb_f32[r * 16u];
            const uint32_t lb = gl_rv::f32_bits(l_new);
            uint32_t *lsd = l_state_u32 + r * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) lsd[k] = lb;
        }
        const uint32_t ab = gl_rv::f32_bits(row_alpha[r]);
        uint32_t *ad = mb_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) ad[k] = ab;
    }

    if (n_kstrips < 4u) {
        auto *pt_u32 = (uint32_t *)kPTiledL1;
        for (uint32_t nb = 0u; nb < my_nb; ++nb) {
            for (uint32_t ks = n_kstrips; ks < 4u; ++ks) {
                uint32_t *dst = pt_u32 + (nb * 4u + ks) * 64u;
                for (uint32_t k = 0u; k < 64u; ++k) dst[k] = 0u;
            }
        }
    }
    FENCE();

    run_local_bf16_matmul(v_tiled_l1, kPTiledL1, kOMatL1, 8u, 4u, 1088u, GL_WFMT_BFP8_NT, my_nb, 4u * 256u);
    run_local_vec(GL_VEC_O_ACCUM_F32, 8u, my_rows, o_acc_l1, kOMatL1, o_acc_l1, 0u, kBcastL1, 0u);
}

// ---- 128-Token Double-Buffered Overlapped Tensix FPU Chunked Prefill Engine (PF128) ----
// Streams each weight chunk ONCE across up to 16 sub-batches (128 tokens) with ct=64 double-buffered X
// so Core 0 reads & multicasts K-chunk kc+1 WHILE all 120 cores' Tensix FPUs compute K-chunk kc!
// Also runs 2-wave shared-KV-block FPU FlashAttention (2x fewer KV DRAM reads per query at depth)!

constexpr uint32_t kPf128XBuf0L1   = 0x038000u; // 512 KiB: [mb=0..1][k=0..127][g=0..7][256B] BF16
constexpr uint32_t kPf128WRingL1   = 0x0B8000u; // 144 KiB: 8 x 18 KiB BFP4 (or 4 x 34 KiB BFP8) weight ring!
constexpr uint32_t kPf128RopeCosL1 = 0x0DC000u; //  32 KiB: persistent strip-major cos[4][128][16] across all 52L
constexpr uint32_t kPf128RopeSinL1 = 0x0E4000u; //  32 KiB: persistent strip-major sin[4][128][16] across all 52L
constexpr uint32_t kPf128TempOutL1 = 0x0EC000u; // 176 KiB: partial FP32 out (<=22x8K) / RedL1 / SwiGLU (44K)
constexpr uint32_t kPf128OutL1     = 0x118000u; // 176 KiB: full 1-pass FP32 out (<=22x8K, ends 0x144000)
constexpr uint32_t kPf128ResidL1   = 0x144000u; //  32 KiB: persistent [n_dim<=4][NB<=16][8][16] FP32 (ends 0x14C000)
// 0x14C000..0x14E000: 8 KiB GL_KV_SCRATCH_ADDR (KV-cores 96..111 only!)
constexpr uint32_t kPf128InvRmsL1  = 0x155000u; //   4 KiB: broadcast inv_rms[<=1024] across all H<=8 halves!
constexpr uint32_t kPf128PtL1      = 0x156000u; //   4 KiB: persistent pt[2048] across all 52L
constexpr uint32_t kPf128XReadyL1  = 0x157000u; // 128 B  : per-rect-leader X-ready flags (ends 0x157080)
constexpr uint32_t kColKvBarArrL1  = 0x157100u; // 128 B  : 1x8 column KV barrier arrival (8 x 16 B)
constexpr uint32_t kColKvBarGoL1   = 0x157180u; //  16 B  : 1x8 column KV barrier release
constexpr uint32_t kColKvBarTxL1   = 0x157190u; //  16 B  : 1x8 column KV barrier tx scratch
static uint32_t g_col_kv_ep = 0u;

static void pf128_rmsnorm(const float *src_base, uint32_t norm_dram_addr, float eps, uint32_t C, uint32_t NB,
                          bool add_to_resid, bool write_pf_act, uint32_t act_half = 0u,
                          uint32_t act_base_off = GL_DSCR_PF_ACT,
                          uint32_t act_half_stride = GL_PF_ACT_HALF_STRIDE,
                          uint32_t load_resid_dram = 0u, uint32_t save_resid_dram = 0u) {
    const volatile GlDecCfg &c = cfg_ro();
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_mine = d1 - d0;
    const uint32_t ch = c.dram_bank;

    // Launch non-blocking pipelined norm weight reads (<=4 reads on tag 4u) + optional overlapped resid load (<=2 reads on tag 8u)
    // and optional overlapped resid save (<=2 NOC1 writes)! Total in-flight NOC0 reads <= 6 (< 8), NOC1 writes <= 2 (< 4)!
    auto *nw = (float *)GL_NORM_SHARD_ADDR;
    uint32_t nw_rd_target = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, norm_dram_addr + g * 64u, GL_NORM_SHARD_ADDR + i * 64u, 64u, 4u, 0u);
        ++nw_rd_target;
    }
    if (load_resid_dram != 0u && n_mine > 0u) {
        const uint32_t tot = n_mine * NB * 512u;
        for (uint32_t off = 0u; off < tot; off += 16384u) {
            const uint32_t chunk = (tot - off > 16384u) ? 16384u : (tot - off);
            noc0_read_raw(c.dram_noc0, load_resid_dram + off, kPf128ResidL1 + off, chunk, 8u, c.bank_sub & 3u);
            ++nw_rd_target;
        }
    }
    uint32_t save_wr_issued = 0u;
    if (save_resid_dram != 0u && n_mine > 0u) {
        save_wr_issued = PHYS_RD32(kNoc1WrAck);
        const uint32_t tot = n_mine * NB * 512u;
        for (uint32_t off = 0u; off < tot; off += 16384u) {
            const uint32_t chunk = (tot - off > 16384u) ? 16384u : (tot - off);
            noc1_write_nb(c.dram_noc1, save_resid_dram + off, kPf128ResidL1 + off, chunk, save_wr_issued,
                          c.bank_sub & 3u);
        }
    }

    constexpr uint32_t kIrBcastL1 = GL_QKV_L1_ADDR + 0x4000u; // 8 KiB (128 x 64 B)
    constexpr uint32_t kWQuadL1   = GL_QKV_L1_ADDR + 0x6000u; // 1 KiB (4 x 256 B)
    constexpr uint32_t kSsTmpL1   = GL_QKV_L1_ADDR + 0x6800u; // 512 B (128 floats)
    const uint32_t n_rows = NB * 8u;

    auto *ss_tmp = (float *)kSsTmpL1;
    for (uint32_t r = 0u; r < GL_PF_MAX_C; ++r) ss_tmp[r] = 0.0f;
    if (n_mine > 0u && n_mine <= 4u) {
        run_local_vec(GL_VEC_SUMSQ_16, n_mine, n_rows, uint32_t(src_base), 0u, kIrBcastL1, n_rows * 64u, 0u, 0u);
        const auto *so = (const float *)kIrBcastL1;
        for (uint32_t r = 0u; r < C; ++r) {
            ss_tmp[r] = so[r * 16u];
        }
    }
    FENCE();
    if (c.num_cores == 120u) {
        // 8-bank parallel reduction (15 cores/bank -> bank leader 0..7 -> Core 0): ZERO Core-0 SFPU launches!
        noc0_write_sync(c.all_coords[ch], kPf128TempOutL1 + c.bank_sub * 512u, kSsTmpL1, 512u);
        sync_chip();
        if (c.bank_sub == 0u) {
            const uint32_t bw = c.bank_workers;
            for (uint32_t r = 0u; r < C; ++r) {
                float tot = 0.0f;
                for (uint32_t s = 0u; s < bw; ++s) {
                    tot += ((const float *)(kPf128TempOutL1 + s * 512u))[r];
                }
                ss_tmp[r] = tot;
            }
            FENCE();
            noc0_write_sync(c.lead_noc0, kPf128TempOutL1 + (16u + ch) * 512u, kSsTmpL1, 512u);
        }
        sync_chip();
        if (c.core_rank == 0u) {
            auto *inv_out = (float *)kPf128InvRmsL1;
            const auto *b0 = (const float *)(kPf128TempOutL1 + 16u * 512u);
            const auto *b1 = (const float *)(kPf128TempOutL1 + 17u * 512u);
            const auto *b2 = (const float *)(kPf128TempOutL1 + 18u * 512u);
            const auto *b3 = (const float *)(kPf128TempOutL1 + 19u * 512u);
            const auto *b4 = (const float *)(kPf128TempOutL1 + 20u * 512u);
            const auto *b5 = (const float *)(kPf128TempOutL1 + 21u * 512u);
            const auto *b6 = (const float *)(kPf128TempOutL1 + 22u * 512u);
            const auto *b7 = (const float *)(kPf128TempOutL1 + 23u * 512u);
            for (uint32_t r = 0u; r < C; ++r) {
                const float tot = (b0[r] + b1[r] + b2[r] + b3[r]) + (b4[r] + b5[r] + b6[r] + b7[r]);
                inv_out[r] = gl_rv::fast_rsqrt(tot * kInvDim + eps);
            }
            FENCE();
            noc0_mcast_all(kPf128InvRmsL1, kPf128InvRmsL1, 512u, false);
        }
        sync_chip();
    } else {
        noc0_write_sync(c.lead_noc0, kPf128TempOutL1 + c.core_rank * 512u, kSsTmpL1, 512u);
        sync_chip();
        if (c.core_rank == 0u) {
            auto *inv_out = (float *)kPf128InvRmsL1;
            for (uint32_t r = 0u; r < C; ++r) {
                float tot = 0.0f;
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                    tot += ((const float *)(kPf128TempOutL1 + cr * 512u))[r];
                }
                inv_out[r] = gl_rv::fast_rsqrt(tot * kInvDim + eps);
            }
            FENCE();
            noc0_mcast_all(kPf128InvRmsL1, kPf128InvRmsL1, 512u, false);
        }
        sync_chip();
    }

    auto *ir_u32 = (uint32_t *)kIrBcastL1;
    const auto *ir_src = (const uint32_t *)kPf128InvRmsL1;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const uint32_t v = (r < C) ? ir_src[r] : 0u;
        uint32_t *dst = ir_u32 + r * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = v;
    }
    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - nw_rd_target) < 0 || !noc_id_idle(kNoc0, 4u) ||
               (load_resid_dram != 0u && !noc_id_idle(kNoc0, 8u))) {
        }
        FENCE();
    }
    auto *wq_u32 = (uint32_t *)kWQuadL1;
    const auto *nw_u32 = (const uint32_t *)nw;
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t *ws = nw_u32 + i * 16u;
        for (uint32_t cp = 0u; cp < 4u; ++cp) {
            uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
        }
    }
    FENCE();

    if (add_to_resid && n_mine > 0u) {
        run_local_vec(GL_VEC_RMS_RESID, n_mine, n_rows, uint32_t(src_base), kIrBcastL1, kPf128ResidL1, n_rows * 64u,
                      kWQuadL1, n_rows * 64u);
    }

    if (write_pf_act) {
        const bool has_mb1 = (NB > 8u);
        const uint32_t strip_bfp8_bytes = has_mb1 ? 2176u : 1088u;
        if (n_mine > 0u) {
            // Exact FP32 RMSNorm -> HW RNE PACR BFP8 (1,088 B per 64-row block, 1.88x smaller DRAM + mcast!)
            // Rows [C..n_rows-1] already zeroed via ir_bcast=0; rows [n_rows..64/128-1] zeroed in Dst by TRISC1!
            run_local_vec(GL_VEC_RMS_BFP8, n_mine, n_rows, uint32_t(src_base), kIrBcastL1, GL_QKV_L1_ADDR, n_rows * 64u,
                          kWQuadL1, strip_bfp8_bytes);
            FENCE();
        }
        if (save_resid_dram != 0u && n_mine > 0u) {
            noc1_wait_writes(save_wr_issued);
        }
        // Write normalized BFP8 strips in MT layout [mb][lk][1088B] (64B aligned!)
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            const uint32_t kc = g >> 7;
            const uint32_t lt = g & 127u;
            const uint32_t first_t = kc * 128u;
            const uint32_t ct = (GL_DIM_STRIPS - first_t < 128u) ? (GL_DIM_STRIPS - first_t) : 128u;
            const uint32_t half_k = ct >> 1;
            const uint32_t qh = (lt >= half_k) ? 1u : 0u;
            const uint32_t lk = qh ? (lt - half_k) : lt;
            const uint32_t chunk_dram =
                c.scratch_dram_addr + act_base_off + act_half * act_half_stride + kc * 131072u;
            const uint32_t strip_l1 = GL_QKV_L1_ADDR + i * strip_bfp8_bytes;
            const uint32_t b0 = (kc * 4u + qh) & 7u;
            noc1_write_nb(c.dram_ch_noc1[b0], chunk_dram + lk * 1088u, strip_l1, 1088u, wr_issued, b0 & 3u);
            if (has_mb1) {
                const uint32_t b1 = (kc * 4u + 2u + qh) & 7u;
                noc1_write_nb(c.dram_ch_noc1[b1], chunk_dram + lk * 1088u, strip_l1 + 1088u, 1088u, wr_issued,
                              b1 & 3u);
            }
        }
        noc1_wait_writes(wr_issued);
        sync_chip();
    }
}

// Fused Multi-Half (post_norm + resid_add + sumsq) -> (next_norm -> BFP8 X_ACT) for H<=8 halves (up to 1,024 tok)!
static void pf128_rmsnorm_pair_multi_half(uint32_t post_norm_dram, float post_eps, uint32_t next_norm_dram,
                                          float next_eps, uint32_t H, const uint32_t *h_C, const uint32_t *h_nb,
                                          uint32_t next_act_off, uint32_t next_act_stride,
                                          uint32_t out_base_0 = kPf128OutL1) {
    const volatile GlDecCfg &c = cfg_ro();
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_mine = d1 - d0;
    const uint32_t ch = c.dram_bank;
    const bool has_next = (next_norm_dram != 0u);

    constexpr uint32_t kWQuadL1      = GL_QKV_L1_ADDR + 0x6000u; // 1 KiB (4 x 256 B)
    constexpr uint32_t kSsTmpL1      = GL_QKV_L1_ADDR + 0x6800u; // 4 KiB (1,024 floats for H<=8; ends 0x033C00 < 0x038000!)
    constexpr uint32_t kRedL1        = 0x038000u;                // 96 KiB: all-reduce staging (dead during Phases 1/2/3!)
    constexpr uint32_t kIrBcastBufs[2] = {0x060000u, 0x062000u}; // 2 x 8 KiB double-buffered ir_bcast (disjoint from kRedL1 [0x038000..0x054000)!)
    constexpr uint32_t kSsOutBufs[2]   = {0x064000u, 0x066000u}; // 2 x 8 KiB double-buffered sumsq output (ends 0x068000 < kResidBuf0=0x0B0000!)
    constexpr uint32_t kResidBuf0    = 0x0B0000u;                // 32 KiB double-buffer 0 for resid load (disjoint from out_base_0>=0x10C000!)
    constexpr uint32_t kResidBuf1    = 0x0B8000u;                // 32 KiB double-buffer 1 for resid load
    constexpr uint32_t kBfp8Buf0     = 0x0C0000u;                // 32 KiB: 2 x 16 KiB double-buffered RMS_BFP8 out
    const uint32_t resid_bufs[2] = {(H == 1u) ? kPf128ResidL1 : kResidBuf0, kResidBuf1};
    auto resid_dram_addr = [&](uint32_t h) -> uint32_t {
        return c.scratch_dram_addr + GL_DSCR_PF512_RESID + (h * 16u + c.bank_sub) * 32768u;
    };
    auto fill_ir_bcast = [&](uint32_t h, uint32_t dst_l1) {
        const uint32_t Ch = h_C[h];
        const uint32_t n_rows = h_nb[h] * 8u;
        auto *ir_u32 = (uint32_t *)dst_l1;
        const auto *ir_src = (const uint32_t *)(kPf128InvRmsL1 + h * 512u);
        for (uint32_t r = 0u; r < n_rows; ++r) {
            const uint32_t v = (r < Ch) ? ir_src[r] : 0u;
            uint32_t *dst = ir_u32 + r * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dst[k] = v;
        }
        FENCE();
    };

    auto allreduce_inv_rms = [&](float eps) {
        const uint32_t red_bytes = H * 512u; // <= 4 KiB (H*8 rows of 16 floats)
        if (c.num_cores == 120u) {
            for (uint32_t h0 = 0u, ci = 0u; h0 < H; h0 += 4u, ++ci) {
                const uint32_t nh = (H - h0 < 4u) ? (H - h0) : 4u;
                const uint32_t cb = nh * 512u;
                noc0_write_nb(c.all_coords[ch], kRedL1 + ci * 0x10000u + c.bank_sub * cb, kSsTmpL1 + h0 * 512u, cb);
            }
            noc0_wait_writes();
            sync_chip();
            if (c.bank_sub == 0u) {
                for (uint32_t h0 = 0u, ci = 0u; h0 < H; h0 += 4u, ++ci) {
                    const uint32_t nh = (H - h0 < 4u) ? (H - h0) : 4u;
                    const uint32_t cb = nh * 512u;
                    run_local_vec(GL_VEC_REDUCE_SUM, c.bank_workers, nh * 8u, kRedL1 + ci * 0x10000u, 0u,
                                  kSsTmpL1 + h0 * 512u, cb, 0u, 0u);
                    FENCE();
                    noc0_write_nb(c.lead_noc0, kRedL1 + ci * 0x10000u + (16u + ch) * cb, kSsTmpL1 + h0 * 512u, cb);
                }
                noc0_wait_writes();
            }
            sync_chip();
            if (c.core_rank == 0u) {
                for (uint32_t h0 = 0u, ci = 0u; h0 < H; h0 += 4u, ++ci) {
                    const uint32_t nh = (H - h0 < 4u) ? (H - h0) : 4u;
                    const uint32_t cb = nh * 512u;
                    run_local_vec(GL_VEC_REDUCE_RSQRT, 8u, nh * 8u, kRedL1 + ci * 0x10000u + 16u * cb,
                                  gl_rv::f32_bits(kInvDim), kPf128InvRmsL1 + h0 * 512u, cb,
                                  gl_rv::f32_bits(eps), 0u);
                }
                FENCE();
                noc0_mcast_all(kPf128InvRmsL1, kPf128InvRmsL1, red_bytes, false);
            }
            sync_chip();
        } else {
            noc0_write_sync(c.lead_noc0, kRedL1 + c.core_rank * red_bytes, kSsTmpL1, red_bytes);
            sync_chip();
            if (c.core_rank == 0u) {
                auto *inv_out = (float *)kPf128InvRmsL1;
                for (uint32_t h = 0u; h < H; ++h) {
                    const uint32_t off = h * 128u;
                    const uint32_t Ch = h_C[h];
                    for (uint32_t r = 0u; r < Ch; ++r) {
                        float tot = 0.0f;
                        for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                            tot += ((const float *)(kRedL1 + cr * red_bytes))[off + r];
                        }
                        inv_out[off + r] = gl_rv::fast_rsqrt(tot * kInvDim + eps);
                    }
                }
                FENCE();
                noc0_mcast_all(kPf128InvRmsL1, kPf128InvRmsL1, red_bytes, false);
            }
            sync_chip();
        }
    };

    // Phase 1: Async fetch post_norm_w + resid(h=0) (if H>1) OVERLAPPED with SUMSQ of all H halves of kPf128OutL1!
    uint32_t nw_rd_target = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, post_norm_dram + g * 64u, GL_NORM_SHARD_ADDR + i * 64u, 64u, 4u, 0u);
        ++nw_rd_target;
    }
    uint32_t res_rd_target = nw_rd_target;
    if (H > 1u && n_mine > 0u) {
        const uint32_t tot = n_mine * h_nb[0] * 512u;
        const uint32_t d_addr = resid_dram_addr(0u);
        for (uint32_t off = 0u; off < tot; off += 16384u) {
            const uint32_t chunk = (tot - off > 16384u) ? 16384u : (tot - off);
            noc0_read_raw(c.dram_noc0, d_addr + off, resid_bufs[0] + off, chunk, 8u, c.bank_sub & 3u);
            ++res_rd_target;
        }
    }

    auto *ss_tmp = (float *)kSsTmpL1;
    const bool can_sumsq = (n_mine > 0u && n_mine <= 4u);
    uint32_t ss_seq = 0u;
    if (can_sumsq && H > 0u) {
        const uint32_t n_rows0 = h_nb[0] * 8u;
        ss_seq = launch_local_vec_async(GL_VEC_SUMSQ_16, n_mine, n_rows0, out_base_0, 0u, kSsOutBufs[0],
                                        n_rows0 * 64u, 0u, 0u);
    }
    for (uint32_t h = 0u; h < H; ++h) {
        const uint32_t Ch = h_C[h];
        float *ss_h = ss_tmp + h * 128u;
        if (can_sumsq) {
            wait_local_vec(ss_seq);
            if (h + 1u < H) {
                const uint32_t nh = h + 1u;
                const uint32_t nr = h_nb[nh] * 8u;
                ss_seq = launch_local_vec_async(GL_VEC_SUMSQ_16, n_mine, nr, out_base_0 + nh * 32768u, 0u,
                                                kSsOutBufs[nh & 1u], nr * 64u, 0u, 0u);
            }
            const auto *so = (const float *)kSsOutBufs[h & 1u];
            for (uint32_t r = 0u; r < Ch; ++r) ss_h[r] = so[r * 16u];
            for (uint32_t r = Ch; r < GL_PF_MAX_C; ++r) ss_h[r] = 0.0f;
        } else {
            for (uint32_t r = 0u; r < GL_PF_MAX_C; ++r) ss_h[r] = 0.0f;
        }
    }
    FENCE();
    allreduce_inv_rms(post_eps);

    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - res_rd_target) < 0 || !noc_id_idle(kNoc0, 4u) ||
               (H > 1u && !noc_id_idle(kNoc0, 8u))) {
        }
        FENCE();
    }
    // Broadcast post_norm_w ONCE for all H halves, and prefetch next_norm_w into GL_NORM_SHARD_ADDR + 0x100!
    auto *wq_u32 = (uint32_t *)kWQuadL1;
    const auto *nw_u32 = (const uint32_t *)GL_NORM_SHARD_ADDR;
    for (uint32_t i = 0u; i < n_mine; ++i) {
        const uint32_t *ws = nw_u32 + i * 16u;
        for (uint32_t cp = 0u; cp < 4u; ++cp) {
            uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
        }
    }
    uint32_t next_nw_target = PHYS_RD32(kNoc0RdResp);
    if (has_next && n_mine > 0u) {
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            noc0_read_raw(c.dram0_noc0, next_norm_dram + g * 64u, GL_NORM_SHARD_ADDR + 0x100u + i * 64u, 64u, 4u, 0u);
            ++next_nw_target;
        }
    }

    // Phase 2: Fused GL_VEC_RMS_RESID_SUMSQ per half with async BRISC ir_bcast fill + double-buffered resid load/save!
    uint32_t save_wr_issued = PHYS_RD32(kNoc1WrAck);
    bool any_saved = false;
    uint32_t nxt_res_target = 0u;
    if (H > 0u && n_mine > 0u) {
        fill_ir_bcast(0u, kIrBcastBufs[0]);
    }
    for (uint32_t h = 0u; h < H; ++h) {
        const uint32_t Ch = h_C[h];
        const uint32_t NBh = h_nb[h];
        const uint32_t n_rows = NBh * 8u;
        const uint32_t cur_tag = 8u + (h & 1u);
        if (H > 1u && h > 0u && n_mine > 0u) {
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
            }
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - nxt_res_target) < 0 || !noc_id_idle(kNoc0, cur_tag)) {
            }
            FENCE();
        }
        // Kick off async load of resid(h+1) into opposite buffer BEFORE launching SFPU on h!
        if (H > 1u && h + 1u < H && n_mine > 0u) {
            const uint32_t nxt_h = h + 1u;
            const uint32_t tot = n_mine * h_nb[nxt_h] * 512u;
            const uint32_t d_addr = resid_dram_addr(nxt_h);
            const uint32_t nxt_tag = 8u + (nxt_h & 1u);
            nxt_res_target = PHYS_RD32(kNoc0RdResp);
            for (uint32_t off = 0u; off < tot; off += 16384u) {
                const uint32_t chunk = (tot - off > 16384u) ? 16384u : (tot - off);
                noc0_read_raw(c.dram_noc0, d_addr + off, resid_bufs[nxt_h & 1u] + off, chunk, nxt_tag, c.bank_sub & 3u);
                ++nxt_res_target;
            }
        }

        const uint32_t src_h = out_base_0 + h * 32768u;
        const uint32_t resid_in = resid_bufs[h & 1u];
        const uint32_t resid_out = (H == 1u || (!has_next && h + 1u == H)) ? kPf128ResidL1 : src_h;
        const uint32_t ir_l1 = kIrBcastBufs[h & 1u];
        const uint32_t ss_out_l1 = kSsOutBufs[h & 1u];
        float *ss_h = ss_tmp + h * 128u;
        if (n_mine > 0u) {
            uint32_t vseq = 0u;
            if (has_next) {
                volatile GlMailbox &m = mb();
                m.w_base_l1 = resid_in;
                m.out_base_l1 = ss_out_l1;
                vseq = launch_local_vec_async(GL_VEC_RMS_RESID_SUMSQ, n_mine, n_rows, src_h, ir_l1, resid_out,
                                              n_rows * 64u, kWQuadL1, n_rows * 64u);
            } else if (resid_out == resid_in) {
                vseq = launch_local_vec_async(GL_VEC_RMS_RESID, n_mine, n_rows, src_h, ir_l1, resid_out, n_rows * 64u,
                                              kWQuadL1, n_rows * 64u);
            } else {
                volatile GlMailbox &m = mb();
                m.w_base_l1 = resid_in;
                m.out_base_l1 = ss_out_l1;
                vseq = launch_local_vec_async(GL_VEC_RMS_RESID_SUMSQ, n_mine, n_rows, src_h, ir_l1, resid_out,
                                              n_rows * 64u, kWQuadL1, n_rows * 64u);
            }
            // OVERLAP BRISC scalar ir_bcast fill for h+1 while TRISC0/1/2 execute SFPU on h!
            if (h + 1u < H) {
                fill_ir_bcast(h + 1u, kIrBcastBufs[(h + 1u) & 1u]);
            }
            wait_local_vec(vseq);
            if (has_next) {
                const auto *so = (const float *)ss_out_l1;
                for (uint32_t r = 0u; r < Ch; ++r) ss_h[r] = so[r * 16u];
                for (uint32_t r = Ch; r < GL_PF_MAX_C; ++r) ss_h[r] = 0.0f;
            }
            if (H > 1u && has_next) {
                const uint32_t tot = n_mine * NBh * 512u;
                const uint32_t d_addr = resid_dram_addr(h);
                for (uint32_t off = 0u; off < tot; off += 16384u) {
                    const uint32_t chunk = (tot - off > 16384u) ? 16384u : (tot - off);
                    noc1_write_nb(c.dram_noc1, d_addr + off, resid_out + off, chunk, save_wr_issued, c.bank_sub & 3u);
                }
                any_saved = true;
            }
        } else if (has_next) {
            for (uint32_t r = 0u; r < GL_PF_MAX_C; ++r) ss_h[r] = 0.0f;
        }
    }
    if (!has_next) {
        if (any_saved) {
            noc1_wait_writes(save_wr_issued);
        }
        return;
    }

    // Phase 3: Overlap residual NOC1 write tail with chip-wide allreduce_inv_rms(next_eps) (NOC0 only)!
    FENCE();
    allreduce_inv_rms(next_eps);
    if (any_saved) {
        noc1_wait_writes(save_wr_issued);
    }
    if (n_mine > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - next_nw_target) < 0 || !noc_id_idle(kNoc0, 4u)) {
        }
        FENCE();
        const auto *nw2_u32 = (const uint32_t *)(GL_NORM_SHARD_ADDR + 0x100u);
        for (uint32_t i = 0u; i < n_mine; ++i) {
            const uint32_t *ws = nw2_u32 + i * 16u;
            for (uint32_t cp = 0u; cp < 4u; ++cp) {
                uint32_t *wd = wq_u32 + (i * 4u + cp) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) wd[k] = ws[k];
            }
        }
        if (H > 0u) {
            fill_ir_bcast(0u, kIrBcastBufs[0]);
        }
    }
    uint32_t wr_issued_prev = 0u, wr_issued_cur = PHYS_RD32(kNoc1WrAck);
    bool has_prev_wr = false;
    for (uint32_t h = 0u; h < H; ++h) {
        const uint32_t NBh = h_nb[h];
        const uint32_t n_rows = NBh * 8u;
        const bool has_mb1 = (NBh > 8u);
        const uint32_t strip_bfp8_bytes = has_mb1 ? 2176u : 1088u;
        const uint32_t resid_src = (H == 1u) ? kPf128ResidL1 : (out_base_0 + h * 32768u);
        const uint32_t bfp8_out_l1 = kBfp8Buf0 + (h & 1u) * 0x4000u;

        if (n_mine > 0u) {
            if (h >= 2u && has_prev_wr) {
                noc1_wait_writes(wr_issued_prev);
            }
            const uint32_t vseq = launch_local_vec_async(GL_VEC_RMS_BFP8, n_mine, n_rows, resid_src,
                                                         kIrBcastBufs[h & 1u], bfp8_out_l1, n_rows * 64u, kWQuadL1,
                                                         strip_bfp8_bytes);
            if (h + 1u < H) {
                fill_ir_bcast(h + 1u, kIrBcastBufs[(h + 1u) & 1u]);
            }
            wait_local_vec(vseq);
            wr_issued_prev = wr_issued_cur;
            for (uint32_t i = 0u; i < n_mine; ++i) {
                const uint32_t g = ch + 8u * (d0 + i);
                const uint32_t kc = g >> 7;
                const uint32_t lt = g & 127u;
                const uint32_t first_t = kc * 128u;
                const uint32_t ct = (GL_DIM_STRIPS - first_t < 128u) ? (GL_DIM_STRIPS - first_t) : 128u;
                const uint32_t half_k = ct >> 1;
                const uint32_t qh = (lt >= half_k) ? 1u : 0u;
                const uint32_t lk = qh ? (lt - half_k) : lt;
                const uint32_t chunk_dram =
                    c.scratch_dram_addr + next_act_off + h * next_act_stride + kc * 131072u;
                const uint32_t strip_l1 = bfp8_out_l1 + i * strip_bfp8_bytes;
                const uint32_t b0 = (kc * 4u + qh) & 7u;
                noc1_write_nb(c.dram_ch_noc1[b0], chunk_dram + lk * 1088u, strip_l1, 1088u, wr_issued_cur, b0 & 3u);
                if (has_mb1) {
                    const uint32_t b1 = (kc * 4u + 2u + qh) & 7u;
                    noc1_write_nb(c.dram_ch_noc1[b1], chunk_dram + lk * 1088u, strip_l1 + 1088u, 1088u, wr_issued_cur,
                                  b1 & 3u);
                }
            }
            has_prev_wr = true;
        }
    }
    if (n_mine > 0u) {
        noc1_wait_writes(wr_issued_cur);
    }
    sync_chip();
}

// Multi-half weight-reuse 64x64 Multi-Tile GEMM (streams weights ONCE across H<=4 halves of 128 tok = up to 512 tok!)
// For BFP8 X (qkvg, mlp_gu, mlp_down): uses ct<=64 double-buffered X_buf0/X_buf1 (2x136 KiB) + 384 KiB W_ring so
// 4 rect leaders read+mcast X[next] COMPLETELY OVERLAPPED with 120-core Tensix FPU compute on X[cur]!
// For BF16 X (o_proj): keeps ct<=128 single-buffered 512 KiB X_buf0 + 144 KiB W_ring.
static void pf_mvmul_multi_half(uint32_t bank_dram_base, uint32_t s0, uint32_t s1, uint32_t total_k_tiles,
                                uint32_t strip_bytes, uint32_t wfmt, uint32_t H, const uint32_t *h_nb,
                                uint32_t out_base_0, uint32_t out_half_stride, uint32_t out_s_off,
                                uint32_t /*temp_out_l1*/, uint32_t act_base_off = GL_DSCR_PF_ACT,
                                uint32_t act_half_stride = GL_PF_ACT_HALF_STRIDE, bool act_bfp8 = true,
                                uint32_t max_n_strips = 12u) {
    const volatile GlDecCfg &c = cfg_ro();
    volatile GlMailbox &m = mb();
    const uint32_t n_strips = (s1 > s0) ? (s1 - s0) : 0u;
    const uint32_t tile_bytes = (wfmt == GL_WFMT_BFP4 || wfmt == GL_WFMT_BFP4_NT) ? 144u : 272u;
    const uint32_t vc = c.bank_sub & 3u;
    const uint32_t src_coord = c.dram_noc0;
    constexpr uint32_t kChunkT = 128u;
    const uint32_t n_chunks = (total_k_tiles + kChunkT - 1u) / kChunkT;

    const uint32_t my_x = g_my_noc0 & 63u;
    const uint32_t my_y = (g_my_noc0 >> 6) & 63u;
    uint32_t my_ri = 0u;
    uint32_t rx0 = 0u, ry0 = 0u, rx1 = 0u, ry1 = 0u;
    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1], x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        if (my_x >= x0 && my_x <= x1 && my_y >= y0 && my_y <= y1) {
            my_ri = ri;
            rx0 = x0; ry0 = y0; rx1 = x1; ry1 = y1;
            break;
        }
    }
    const bool rect_multi = !(rx0 == rx1 && ry0 == ry1);
    const bool am_tl = (my_x == rx0 && my_y == ry0);
    const bool am_br = (my_x == rx1 && my_y == ry1);
    const uint32_t rect_noc0 = rx1 | (ry1 << 6) | (rx0 << 12) | (ry0 << 18);
    const uint32_t rect_noc1 = rx0 | (ry0 << 6) | (rx1 << 12) | (ry1 << 18);

    // Double-buffered ct<=128 BFP8 X (X_buf0=0x029000, X_buf1=0x06D000, W_ring=0x0B1000) whenever all strips fit!
    // Covers qkvg (<=5 strips), mlp_gu (<=8 BFP4 strips across full H=8 or <=12 BFP4 across H<=4), AND mlp_down (<=4)!
    // When H==1, preserve persistent kPf128RopeCosL1/SinL1 at [0x0DC000..0x0EC000); when H>1, RoPE is reloaded per SWA layer.
    const uint32_t max_w_stride = (kChunkT * tile_bytes + 15u) & ~15u;
    const uint32_t db_w_limit = (H > 1u) ? ((out_base_0 > 0x0B1000u) ? (out_base_0 - 0x0B1000u) : 0u) : 0x02B000u;
    // CRITICAL: branch decision MUST be uniform across all 120 cores (use max_n_strips, NEVER per-core n_strips)!
    const bool use_db_x = act_bfp8 && (max_n_strips <= 12u) && (max_n_strips * max_w_stride <= db_w_limit);

    if (use_db_x) {
        constexpr uint32_t kXBufs[2] = {0x029000u, 0x06D000u};
        constexpr uint32_t kWRingDb = 0x0B1000u;

        auto load_mcast_kc = [&](uint32_t kc, uint32_t h, uint32_t buf_idx, uint32_t x_ep) {
            const uint32_t first_t = kc * kChunkT;
            const uint32_t ct = (total_k_tiles - first_t < kChunkT) ? (total_k_tiles - first_t) : kChunkT;
            const uint32_t half_k = ct >> 1;
            const uint32_t NB = h_nb[h];
            const uint32_t chunk_dram =
                c.scratch_dram_addr + act_base_off + h * act_half_stride + kc * 131072u;
            const uint32_t x_buf = kXBufs[buf_idx];
            const uint32_t flag_base = kPf128XReadyL1 + buf_idx * 32u;
            if (NB > 8u) {
                if (am_tl) {
                    const uint32_t ba = (kc * 4u + 0u) & 7u;
                    const uint32_t bb = (kc * 4u + 1u) & 7u;
                    const uint32_t b0_bytes = half_k * 1088u;
                    const uint32_t b1_bytes = (ct - half_k) * 1088u;
                    if ((my_ri & 1u) == 0u) {
                        noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[ba], chunk_dram, x_buf,
                                                b0_bytes);
                        noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                                x_buf + b0_bytes, b1_bytes);
                    } else {
                        noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                                x_buf + b0_bytes, b1_bytes);
                        noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[ba], chunk_dram, x_buf,
                                                b0_bytes);
                    }
                    volatile uint32_t *fp = (volatile uint32_t *)flag_base;
                    fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (rect_multi) noc_mcast_rect_16(kNoc0, rect_noc0, flag_base);
                }
                if (am_br) {
                    const uint32_t ba = (kc * 4u + 2u) & 7u;
                    const uint32_t bb = (kc * 4u + 3u) & 7u;
                    const uint32_t mb1_off = ct * 1088u;
                    const uint32_t b2_bytes = half_k * 1088u;
                    const uint32_t b3_bytes = (ct - half_k) * 1088u;
                    if ((my_ri & 1u) == 0u) {
                        noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[ba], chunk_dram,
                                                x_buf + mb1_off, b2_bytes);
                        noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                                x_buf + mb1_off + b2_bytes, b3_bytes);
                    } else {
                        noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                                x_buf + mb1_off + b2_bytes, b3_bytes);
                        noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[ba], chunk_dram,
                                                x_buf + mb1_off, b2_bytes);
                    }
                    volatile uint32_t *fp = (volatile uint32_t *)(flag_base + 16u);
                    fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (rect_multi) noc_mcast_rect_16(kNoc1, rect_noc1, flag_base + 16u);
                }
            } else {
                if (am_tl) {
                    const uint32_t ba = (kc * 4u + 0u) & 7u;
                    noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[ba], chunk_dram, x_buf,
                                            half_k * 1088u);
                    volatile uint32_t *fp = (volatile uint32_t *)flag_base;
                    fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (rect_multi) noc_mcast_rect_16(kNoc0, rect_noc0, flag_base);
                }
                if (am_br) {
                    const uint32_t bb = (kc * 4u + 1u) & 7u;
                    noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                            x_buf + half_k * 1088u, (ct - half_k) * 1088u);
                    volatile uint32_t *fp = (volatile uint32_t *)(flag_base + 16u);
                    fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (rect_multi) noc_mcast_rect_16(kNoc1, rect_noc1, flag_base + 16u);
                }
            }
        };

        auto wait_x_buf = [&](uint32_t buf_idx, uint32_t x_ep) {
            const uint32_t flag_base = kPf128XReadyL1 + buf_idx * 32u;
            for (uint32_t side = 0u; side < 2u; ++side) {
                volatile uint32_t *fp = (volatile uint32_t *)(flag_base + side * 16u);
                while (*fp < x_ep) {
                    FENCE();
                }
            }
            FENCE();
        };

        const uint32_t rect_w = rx1 - rx0 + 1u;
        const uint32_t rect_h = ry1 - ry0 + 1u;
        const uint32_t rect_n = rect_w * rect_h;
        const uint32_t local_idx = (my_y - ry0) * rect_w + (my_x - rx0);
        const uint32_t tl_coord = rx0 | (ry0 << 6);
        const uint32_t br_coord = rx1 | (ry1 << 6);
        const uint32_t total_steps = n_chunks * H;

        uint32_t cur_buf = 0u;
        uint32_t cur_ep = ++g_x_ready_ep;
        load_mcast_kc(0u, 0u, cur_buf, cur_ep);

        uint32_t step_i = 0u;
        uint32_t prev_done_ep = 0u;
        uint32_t wr1_done_cnt = PHYS_RD32(kNoc1WrAck);
        bool any_done_sent = false;
        for (uint32_t kc = 0u; kc < n_chunks; ++kc) {
            const uint32_t first_t = kc * kChunkT;
            const uint32_t ct = (total_k_tiles - first_t < kChunkT) ? (total_k_tiles - first_t) : kChunkT;
            const uint32_t w_chunk_bytes = ct * tile_bytes;
            const uint32_t stride = (w_chunk_bytes + 15u) & ~15u;
            const uint32_t ring_slots = (n_strips > 0u) ? n_strips : 1u;
            const uint32_t max_in = (w_chunk_bytes > 20480u) ? 2u : 3u;

            for (uint32_t h = 0u; h < H; ++h, ++step_i) {
                const uint32_t NB = h_nb[h];
                const bool has_nxt = (step_i + 1u < total_steps);
                const uint32_t nxt_kc = (h + 1u < H) ? kc : (kc + 1u);
                const uint32_t nxt_h = (h + 1u < H) ? (h + 1u) : 0u;
                const uint32_t nxt_buf = cur_buf ^ 1u;

                uint32_t issued = 0u, landed = 0u;
                uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                uint32_t slot_rd_target[12]{};
                uint32_t iss_slot = 0u, lnd_slot = 0u;
                if (h == 0u && n_strips > 0u && !am_tl && !am_br) {
                    const uint32_t pref = (n_strips < max_in) ? n_strips : max_in;
                    while (issued < pref) {
                        const uint32_t ls = s0 + issued;
                        noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes + first_t * tile_bytes,
                                          kWRingDb + iss_slot * stride, w_chunk_bytes, iss_slot & 7u, vc, rd_issued);
                        slot_rd_target[iss_slot] = rd_issued;
                        if (++iss_slot == ring_slots) iss_slot = 0u;
                        ++issued;
                    }
                }

                wait_x_buf(cur_buf, cur_ep);

                uint32_t seq = 0u;
                if (n_strips > 0u) {
                    const uint32_t dst_h = out_base_0 + h * out_half_stride + out_s_off * NB * 512u;
                    setup_mvmul_cfg(wfmt, 16u, true);
                    m.cmd = GL_WCMD_MVMUL_MT;
                    m.num_strips = n_strips;
                    m.k_tiles = ct;
                    m.wfmt = wfmt;
                    m.num_rows = 16u;
                    m.w_ring_slots = ring_slots;
                    m.w_ring_stride = stride;
                    m.out_base_l1 = dst_h;
                    m.out_stride = 8u * 64u;
                    m.x_act_addr = kXBufs[cur_buf];
                    m.w_base_l1 = kWRingDb;
                    m.num_sub = NB;
                    m.x_sub_stride = ct * 256u;
                    m.vec_mode = 1u;
                    m.pack_l1_acc = (kc > 0u) ? 1u : 0u;
                    m.w_ready = (h == 0u) ? 0u : n_strips;
                    m.w_free = 0u;
                    m.out_ready = 0u;
                    FENCE();
                    seq = ++g_worker_seq;
                    m.go = seq;
                    FENCE();

                    if (h == 0u) {
                        while (m.sem_init_done != seq) {
                            FENCE();
                        }
                        volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 2u * 4u);
                        while (landed < n_strips) {
                            while (issued < n_strips && (issued - landed) < max_in &&
                                   (issued < ring_slots || (*unpacked_gpr & 0xFFFFu) > (issued - ring_slots))) {
                                const uint32_t ls = s0 + issued;
                                noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes + first_t * tile_bytes,
                                                  kWRingDb + iss_slot * stride, w_chunk_bytes, iss_slot & 7u, vc,
                                                  rd_issued);
                                slot_rd_target[iss_slot] = rd_issued;
                                if (++iss_slot == ring_slots) iss_slot = 0u;
                                ++issued;
                            }
                            while (landed < issued) {
                                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lnd_slot]) < 0 ||
                                    !noc_id_idle(kNoc0, lnd_slot & 7u)) {
                                    break;
                                }
                                ++landed;
                                m.w_ready = landed;
                                FENCE();
                                if (++lnd_slot == ring_slots) lnd_slot = 0u;
                            }
                        }
                    }
                }

                uint32_t nxt_ep = 0u;
                if (has_nxt) {
                    // Before overwriting nxt_buf (used by step_i - 1), rect leaders wait ONLY for own rect cores!
                    if (step_i >= 1u && rect_multi && (am_tl || am_br)) {
                        for (uint32_t i = 0u; i < rect_n; ++i) {
                            volatile uint32_t *rp = (volatile uint32_t *)(kRectDoneL1 + i * 16u);
                            while (*rp < prev_done_ep) {
                                FENCE();
                            }
                        }
                        FENCE();
                    }
                    nxt_ep = ++g_x_ready_ep;
                    load_mcast_kc(nxt_kc, nxt_h, nxt_buf, nxt_ep);
                }

                if (n_strips > 0u) {
                    for (uint32_t r = 1u; r <= 4u; ++r) {
                        while (m.done[r] != seq) {
                            FENCE();
                        }
                    }
                    FENCE();
                }

                // Lock-free 1-way arrival (NO sync_chip()!): notify own rect leaders that cur_buf is free for step_i+2!
                if (step_i + 2u < total_steps) {
                    const uint32_t done_ep = ++g_rect_done_ep;
                    if (rect_multi) {
                        const uint32_t tx_base = kRectDoneTxL1 + (done_ep & 3u) * 32u;
                        if (am_tl) {
                            ((volatile uint32_t *)(kRectDoneL1 + local_idx * 16u))[0] = done_ep;
                        } else {
                            volatile uint32_t *tx = (volatile uint32_t *)tx_base;
                            tx[0] = done_ep; tx[1] = 0u; tx[2] = 0u; tx[3] = 0u;
                            FENCE();
                            noc0_write_nb(tl_coord, kRectDoneL1 + local_idx * 16u, tx_base, 16u);
                        }
                        if (am_br) {
                            ((volatile uint32_t *)(kRectDoneL1 + local_idx * 16u))[0] = done_ep;
                        } else {
                            volatile uint32_t *tx = (volatile uint32_t *)(tx_base + 16u);
                            tx[0] = done_ep; tx[1] = 0u; tx[2] = 0u; tx[3] = 0u;
                            FENCE();
                            noc1_write_nb(br_coord, kRectDoneL1 + local_idx * 16u, tx_base + 16u, 16u, wr1_done_cnt,
                                          0u);
                        }
                        any_done_sent = true;
                    }
                    prev_done_ep = done_ep;
                }
                cur_buf = nxt_buf;
                cur_ep = nxt_ep;
            }
        }
        if (any_done_sent) {
            if (!am_tl) noc0_wait_writes();
            if (!am_br) noc1_wait_writes(wr1_done_cnt);
        }
        sync_chip();
        return;
    }

    // Single-buffered X path (mlp_gu with 224 KiB W_ring, and BF16 X o_proj)
    const uint32_t x_blk_b = act_bfp8 ? 1088u : 2048u;
    const uint32_t w_ring_l1 = act_bfp8 ? 0x07C000u : kPf128WRingL1;
    for (uint32_t kc = 0u; kc < n_chunks; ++kc) {
        const uint32_t first_t = kc * kChunkT;
        const uint32_t ct = (total_k_tiles - first_t < kChunkT) ? (total_k_tiles - first_t) : kChunkT;
        const uint32_t half_k = ct >> 1;
        const uint32_t w_chunk_bytes = ct * tile_bytes;
        const uint32_t stride = (w_chunk_bytes + 15u) & ~15u;
        const uint32_t ring_slots = act_bfp8 ? ((stride <= 18432u) ? 12u : 6u) : ((stride <= 18432u) ? 8u : 4u);
        const uint32_t max_in = (w_chunk_bytes > 20480u) ? 2u : 3u;

        for (uint32_t h = 0u; h < H; ++h) {
            const uint32_t NB = h_nb[h];
            const uint32_t x_ep = ++g_x_ready_ep;
            const uint32_t chunk_dram =
                c.scratch_dram_addr + act_base_off + h * act_half_stride + kc * 131072u;

            if (NB > 8u) {
                if (am_tl) {
                    const uint32_t ba = (kc * 4u + 0u) & 7u;
                    const uint32_t bb = (kc * 4u + 1u) & 7u;
                    const uint32_t b0_bytes = half_k * x_blk_b;
                    const uint32_t b1_bytes = (ct - half_k) * x_blk_b;
                    if ((my_ri & 1u) == 0u) {
                        noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[ba], chunk_dram,
                                                kPf128XBuf0L1, b0_bytes);
                        noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                                kPf128XBuf0L1 + b0_bytes, b1_bytes);
                    } else {
                        noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                                kPf128XBuf0L1 + b0_bytes, b1_bytes);
                        noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[ba], chunk_dram,
                                                kPf128XBuf0L1, b0_bytes);
                    }
                    volatile uint32_t *fp = (volatile uint32_t *)kPf128XReadyL1;
                    fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (rect_multi) noc_mcast_rect_16(kNoc0, rect_noc0, kPf128XReadyL1);
                }
                if (am_br) {
                    const uint32_t ba = (kc * 4u + 2u) & 7u;
                    const uint32_t bb = (kc * 4u + 3u) & 7u;
                    const uint32_t mb1_off = ct * x_blk_b;
                    const uint32_t b2_bytes = half_k * x_blk_b;
                    const uint32_t b3_bytes = (ct - half_k) * x_blk_b;
                    if ((my_ri & 1u) == 0u) {
                        noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[ba], chunk_dram,
                                                kPf128XBuf0L1 + mb1_off, b2_bytes);
                        noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                                kPf128XBuf0L1 + mb1_off + b2_bytes, b3_bytes);
                    } else {
                        noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                                kPf128XBuf0L1 + mb1_off + b2_bytes, b3_bytes);
                        noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[ba], chunk_dram,
                                                kPf128XBuf0L1 + mb1_off, b2_bytes);
                    }
                    volatile uint32_t *fp = (volatile uint32_t *)(kPf128XReadyL1 + 16u);
                    fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (rect_multi) noc_mcast_rect_16(kNoc1, rect_noc1, kPf128XReadyL1 + 16u);
                }
            } else {
                if (am_tl) {
                    const uint32_t ba = (kc * 4u + 0u) & 7u;
                    noc_read_and_mcast_rect(kNoc0, rect_noc0, rect_multi, c.dram_ch_noc0[ba], chunk_dram, kPf128XBuf0L1,
                                            half_k * x_blk_b);
                    volatile uint32_t *fp = (volatile uint32_t *)kPf128XReadyL1;
                    fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (rect_multi) noc_mcast_rect_16(kNoc0, rect_noc0, kPf128XReadyL1);
                }
                if (am_br) {
                    const uint32_t bb = (kc * 4u + 1u) & 7u;
                    noc_read_and_mcast_rect(kNoc1, rect_noc1, rect_multi, c.dram_ch_noc0[bb], chunk_dram,
                                            kPf128XBuf0L1 + half_k * x_blk_b, (ct - half_k) * x_blk_b);
                    volatile uint32_t *fp = (volatile uint32_t *)(kPf128XReadyL1 + 16u);
                    fp[0] = x_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (rect_multi) noc_mcast_rect_16(kNoc1, rect_noc1, kPf128XReadyL1 + 16u);
                }
            }

            uint32_t issued = 0u, landed = 0u;
            uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
            uint32_t slot_rd_target[12]{};
            uint32_t iss_slot = 0u, lnd_slot = 0u;
            if (h == 0u && n_strips > 0u && !am_tl && !am_br) {
                const uint32_t pref = (n_strips < max_in) ? n_strips : max_in;
                while (issued < pref) {
                    const uint32_t ls = s0 + issued;
                    noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes + first_t * tile_bytes,
                                      w_ring_l1 + iss_slot * stride, w_chunk_bytes, iss_slot & 7u, vc, rd_issued);
                    slot_rd_target[iss_slot] = rd_issued;
                    if (++iss_slot == ring_slots) iss_slot = 0u;
                    ++issued;
                }
            }

            for (uint32_t side = 0u; side < 2u; ++side) {
                volatile uint32_t *fp = (volatile uint32_t *)(kPf128XReadyL1 + side * 16u);
                while (*fp < x_ep) {
                    FENCE();
                }
            }
            FENCE();

            if (n_strips > 0u) {
                const uint32_t dst_h = out_base_0 + h * out_half_stride + out_s_off * NB * 512u;

                setup_mvmul_cfg(wfmt, 16u, act_bfp8);
                m.cmd = GL_WCMD_MVMUL_MT;
                m.num_strips = n_strips;
                m.k_tiles = ct;
                m.wfmt = wfmt;
                m.num_rows = 16u;
                m.w_ring_slots = ring_slots;
                m.w_ring_stride = stride;
                m.out_base_l1 = dst_h;
                m.out_stride = 8u * 64u;
                m.x_act_addr = kPf128XBuf0L1;
                m.w_base_l1 = w_ring_l1;
                m.num_sub = NB;
                m.x_sub_stride = ct * 256u;
                m.vec_mode = act_bfp8 ? 1u : 0u;
                m.pack_l1_acc = (kc > 0u) ? 1u : 0u;
                m.w_ready = (h == 0u) ? 0u : n_strips;
                m.w_free = 0u;
                m.out_ready = 0u;
                FENCE();
                const uint32_t seq = ++g_worker_seq;
                m.go = seq;
                FENCE();

                if (h == 0u) {
                    while (m.sem_init_done != seq) {
                        FENCE();
                    }
                    volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 2u * 4u);

                    while (landed < n_strips) {
                        while (issued < n_strips && (issued - landed) < max_in &&
                               (issued < ring_slots || (*unpacked_gpr & 0xFFFFu) > (issued - ring_slots))) {
                            const uint32_t ls = s0 + issued;
                            noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes + first_t * tile_bytes,
                                              w_ring_l1 + iss_slot * stride, w_chunk_bytes, iss_slot & 7u, vc,
                                              rd_issued);
                            slot_rd_target[iss_slot] = rd_issued;
                            if (++iss_slot == ring_slots) iss_slot = 0u;
                            ++issued;
                        }
                        while (landed < issued) {
                            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lnd_slot]) < 0 ||
                                !noc_id_idle(kNoc0, lnd_slot & 7u)) {
                                break;
                            }
                            ++landed;
                            m.w_ready = landed;
                            FENCE();
                            if (++lnd_slot == ring_slots) lnd_slot = 0u;
                        }
                    }
                }
                for (uint32_t r = 1u; r <= 4u; ++r) {
                    while (m.done[r] != seq) {
                        FENCE();
                    }
                }
                FENCE();
            }
            sync_chip();
        }
    }
}

[[gnu::noinline]] static void pf128_run_attention(const volatile GlLayerDesc &L, uint32_t C, uint32_t NB, uint32_t start_pos,
                                bool write_kv, uint32_t qkvg_out_base, uint32_t act_half) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t strip_stride = NB * 512u;

    // Disjoint attention scratch strictly inside [0x038000..0x06C000), well below kPf128RopeCosL1 (0x0DC000)!
    constexpr uint32_t kRaw0L1     = 0x038000u; // 32 KiB: Q (cores 0..95) or K (cores 96..111)
    constexpr uint32_t kRaw1L1     = 0x040000u; // 32 KiB: Gate wave0 (+0) + wave1 (+0x4000) or V (cores 96..111)
    constexpr uint32_t kQTiledL1   = 0x048000u; // 16 KiB: Q_tiled wave0 (+0, 6 KiB) + wave1 (+0x2000, 6 KiB)
    constexpr uint32_t kOAccL1     = 0x04C000u; // 32 KiB: O_acc wave0 (+0, 12 KiB) + wave1 (+0x4000, 12 KiB)
    constexpr uint32_t kKvRingL1   = 0x054000u; // 72 KiB: 4-slot BFP8 KV ring (4 x 0x4800u = 18 KiB; K at +0, V at +0x2400)
    constexpr uint32_t kKvSlotStr  = 0x004800u;
    constexpr uint32_t kKvVOff     = 0x002400u;
    constexpr uint32_t kMlState0L1 = 0x068000u; //  6 KiB: wave 0 m_row (+0) / l_row (+0x800) / alpha (+0x1000)
    constexpr uint32_t kMlState1L1 = 0x06A000u; //  6 KiB: wave 1 m_row (+0) / l_row (+0x800) / alpha (+0x1000)

    // Balanced causal query-split: give FEWER sub-batches to later causal Part 2 ({6,5,5} at NB=16 instead of {5,5,6}!)
    uint32_t p_nb0[3], p_mynb[3];
    p_nb0[0] = 0u;
    p_nb0[1] = (NB + 2u) / 3u;
    p_nb0[2] = (2u * NB + 2u) / 3u;
    p_mynb[0] = p_nb0[1];
    p_mynb[1] = p_nb0[2] - p_nb0[1];
    p_mynb[2] = NB - p_nb0[2];

    // 1. Scatter qkvg strips from qkvg_out_base to 96 Query-Split cores (0..95) and 16 KV cores (96..111)!
    // On 120-core P150 (12 cols x 10 rows, row-major), map (part, hk, sub_col, row=0..7) so each vertical 1x8 column
    // shares IDENTICAL (part, hk) -> 1x8 NOC0/NOC1 column multicast cuts KV DRAM reads by 8x inside FA_LOOP!
    auto pf_attn_rank = [&](uint32_t p, uint32_t qh) -> uint32_t {
        if (c.num_cores == 120u) {
            const uint32_t hk_m = qh >> 4;
            const uint32_t sub_m = (qh >> 3) & 1u;
            const uint32_t row_m = qh & 7u;
            const uint32_t col_m = p * 4u + hk_m * 2u + sub_m;
            return row_m * 12u + col_m;
        }
        return qh + p * 32u;
    };
    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(GL_QKVG_SPB, q0, q1);
    for (uint32_t i = 0u; i < (q1 - q0); ++i) {
        const uint32_t g = ch + 8u * (q0 + i);
        const uint32_t src_l1 = qkvg_out_base + i * strip_stride;
        if (g < 256u) {
            const uint32_t qh = g >> 3;
            const uint32_t d_in = g & 7u;
            for (uint32_t p = 0u; p < 3u; ++p) {
                if (p_mynb[p] == 0u) continue;
                const uint32_t bytes = p_mynb[p] * 512u;
                noc0_write_nb(c.all_coords[pf_attn_rank(p, qh)], kRaw0L1 + d_in * bytes, src_l1 + p_nb0[p] * 512u,
                              bytes);
            }
        } else if (g < 272u) {
            const uint32_t hk = (g - 256u) >> 3;
            for (uint32_t nb = 0u; nb < NB; ++nb) {
                noc0_write_nb(c.all_coords[96u + hk * 8u + (nb >> 1)], kRaw0L1 + ((g & 7u) * 2u + (nb & 1u)) * 512u,
                              src_l1 + nb * 512u, 512u);
            }
        } else if (g < 288u) {
            const uint32_t hk = (g - 272u) >> 3;
            for (uint32_t nb = 0u; nb < NB; ++nb) {
                noc0_write_nb(c.all_coords[96u + hk * 8u + (nb >> 1)], kRaw1L1 + ((g & 7u) * 2u + (nb & 1u)) * 512u,
                              src_l1 + nb * 512u, 512u);
            }
        } else {
            const uint32_t qh = (g - 288u) >> 3;
            const uint32_t d_in = (g - 288u) & 7u;
            for (uint32_t p = 0u; p < 3u; ++p) {
                const uint32_t mnb = p_mynb[p];
                if (mnb == 0u) continue;
                const uint32_t w0_nb = (mnb < 3u) ? mnb : 3u;
                const uint32_t w0_bytes = w0_nb * 512u;
                const uint32_t dst_c = c.all_coords[pf_attn_rank(p, qh)];
                noc0_write_nb(dst_c, kRaw1L1 + d_in * w0_bytes, src_l1 + p_nb0[p] * 512u, w0_bytes);
                if (mnb > 3u) {
                    const uint32_t w1_nb = mnb - 3u;
                    const uint32_t w1_bytes = w1_nb * 512u;
                    noc0_write_nb(dst_c, kRaw1L1 + 0x4000u + d_in * w1_bytes, src_l1 + (p_nb0[p] + 3u) * 512u,
                                  w1_bytes);
                }
            }
        }
    }
    noc0_wait_writes();
    sync_chip();

    const auto *pt = (const uint16_t *)kPf128PtL1;
    const auto *rcos_all = (const float *)kPf128RopeCosL1;
    const auto *rsin_all = (const float *)kPf128RopeSinL1;

    // 2. 96-core 32-lane SFPU QK-norm + RoPE/NoPE + BF16 pack (ZERO BRISC loop!) + 16-core KV write!
    if (rank < 96u) {
        const uint32_t part = (c.num_cores == 120u) ? ((rank % 12u) >> 2) : (rank >> 5);
        const uint32_t nb0 = p_nb0[part];
        const uint32_t my_nb = p_mynb[part];
        if (my_nb > 0u) {
            const uint32_t my_strip_stride = my_nb * 512u;
            const uint32_t n_waves = (my_nb > 3u) ? 2u : 1u;
            for (uint32_t w = 0u; w < n_waves; ++w) {
                const uint32_t w_nb_off = w * 3u;
                const uint32_t w_nb = (w == 0u) ? ((my_nb < 3u) ? my_nb : 3u) : (my_nb - 3u);
                const uint32_t w_r0_abs = (nb0 + w_nb_off) * 8u;
                const uint32_t w_rows = w_nb * 8u;
                const uint32_t w_C = (C > w_r0_abs) ? ((C - w_r0_abs < w_rows) ? (C - w_r0_abs) : w_rows) : 0u;
                const uint32_t qt_addr = kQTiledL1 + w * 0x2000u;
                run_local_vec(GL_VEC_QKNORM_ROPE_BF16, L.is_global + 1u, w_rows, kRaw0L1 + w_nb_off * 512u,
                              kPf128RopeCosL1 + w_r0_abs * 64u, qt_addr, my_strip_stride,
                              kPf128RopeSinL1 + w_r0_abs * 64u, 2048u);
                if (w_C < w_rows) {
                    // Multi-Tile layout is [kt=0..7][lr_all=0..w_rows-1][16 BF16] (32 B = 8 u32 per row)!
                    auto *qt_u32 = (uint32_t *)qt_addr;
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        for (uint32_t lr_all = w_C; lr_all < w_rows; ++lr_all) {
                            uint32_t *td = qt_u32 + (kt * w_rows + lr_all) * 8u;
                            for (uint32_t k = 0u; k < 8u; ++k) td[k] = 0u;
                        }
                    }
                    FENCE();
                }
            }
        }
    } else if (rank >= 96u && rank < 112u && write_kv) {
        const uint32_t hk = (rank - 96u) >> 3;
        const uint32_t slot = (rank - 96u) & 7u;
        const uint32_t r_start = slot * 16u;
        if (r_start < C) {
            const uint32_t r_end = (r_start + 16u < C) ? (r_start + 16u) : C;
            if ((r_end - r_start) == 16u && ((start_pos + r_start) & 15u) == 0u) {
                // Fast aligned 16-token path: ONE 3-TRISC SFPU K-norm+RoPE + HW RNE PACR BFP8 for BOTH K and V!
                constexpr uint32_t k_pk_l1 = GL_KV_SCRATCH_ADDR;           // 2,176 B (64B aligned!)
                constexpr uint32_t v_pk_l1 = GL_KV_SCRATCH_ADDR + 2176u;   // 2,176 B (64B aligned: 128B exp + 8x256B dat!)
                constexpr uint32_t v_exp_l1 = GL_KV_SCRATCH_ADDR + 4352u;  //   512 B (8x64B, exp placed at +ks*16!)
                run_local_vec(GL_VEC_KV_PACK_BFP8, L.is_global + 1u, 16u, kRaw0L1,
                              kPf128RopeCosL1 + r_start * 64u, k_pk_l1, kRaw1L1,
                              kPf128RopeSinL1 + r_start * 64u, 2176u);
                const uint32_t p0 = start_pos + r_start;
                const uint32_t lb = p0 >> 6;
                const uint32_t ks = (p0 & 63u) >> 4;
                const uint32_t ks_al64 = ks * 16u;
                const uint32_t phys_blk = pt[lb];
                const uint32_t kv_bank = phys_blk & 7u;
                const uint32_t kv_local = phys_blk >> 3;
                const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];
                // Align the 8x16B V exponent rows to src%64 == ks*16 (32 u32 copies; V mantissas already 64B aligned!)
                const auto *ve_src = (const uint32_t *)v_pk_l1;
                for (uint32_t d = 0u; d < 8u; ++d) {
                    auto *ve_dst = (uint32_t *)(v_exp_l1 + d * 64u + ks_al64);
                    ve_dst[0] = ve_src[d * 4u + 0u];
                    ve_dst[1] = ve_src[d * 4u + 1u];
                    ve_dst[2] = ve_src[d * 4u + 2u];
                    ve_dst[3] = ve_src[d * 4u + 3u];
                }
                FENCE();
                const uint32_t k_strip_dram = blk_base + hk * GL_KV_HEAD_BYTES + ks * 2176u;
                const uint32_t v_head_dram = blk_base + (2u + hk) * GL_KV_HEAD_BYTES;
                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                noc1_write_nb(dst_noc1, k_strip_dram, k_pk_l1, 2176u, wr_issued, hk);
                for (uint32_t d = 0u; d < 8u; ++d) {
                    noc1_write_nb(dst_noc1, v_head_dram + d * 1088u + ks_al64, v_exp_l1 + d * 64u + ks_al64, 16u,
                                  wr_issued, hk);
                    noc1_write_nb(dst_noc1, v_head_dram + d * 1088u + 64u + ks * 256u, v_pk_l1 + 128u + d * 256u,
                                  256u, wr_issued, hk);
                }
                noc1_wait_writes(wr_issued);
            } else if ((start_pos & 15u) == 0u || (slot & 1u) == 0u) {
                // Aligned tail (<16 tok) OR even slot of an unaligned start_pos (phase 0): zero overlap with other active slots!
                auto *kv_tmp = (uint16_t *)GL_KV_SCRATCH_ADDR;
                auto *tmp_k = (float *)GL_QKV_L1_ADDR;
                auto *tmp_v = (float *)(GL_QKV_L1_ADDR + 512u);
                float rcos_row[64], rsin_row[64];
                for (uint32_t rr = r_start; rr < r_end; ++rr) {
                    const uint32_t p = start_pos + rr;
                    const uint32_t lb = p >> 6;
                    const uint32_t tok_in_blk = p & 63u;
                    const uint32_t lnb = (rr >> 3) & 1u;
                    const uint32_t lr = rr & 7u;
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        const auto *sk = (const uint32_t *)(kRaw0L1 + (s * 2u + lnb) * 512u) + lr * 16u;
                        const auto *sv = (const uint32_t *)(kRaw1L1 + (s * 2u + lnb) * 512u) + lr * 16u;
                        auto *dk = (uint32_t *)tmp_k + s * 16u;
                        auto *dv = (uint32_t *)tmp_v + s * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) { dk[k] = sk[k]; dv[k] = sv[k]; }
                    }
                    if (L.is_global == 0u) {
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            const float *cs = rcos_all + s * 2048u + rr * 16u;
                            const float *sn = rsin_all + s * 2048u + rr * 16u;
                            for (uint32_t k = 0u; k < 16u; ++k) {
                                rcos_row[s * 16u + k] = cs[k];
                                rsin_row[s * 16u + k] = sn[k];
                            }
                        }
                    }
                    qk_norm_and_rope_128_nv(tmp_k, L.is_global, rcos_row, rsin_row);
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                        kv_tmp[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                        kv_tmp[128u + d] = gl_rv::f32_to_bf16(tmp_v[d]);
                    }
                    FENCE();
                    const uint32_t phys_blk = pt[lb];
                    const uint32_t kv_bank = phys_blk & 7u;
                    const uint32_t kv_local = phys_blk >> 3;
                    const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                    kv_write_tiled_1tok(c.dram_ch_noc0[kv_bank], c.dram_ch_noc1[kv_bank], blk_base, hk, tok_in_blk,
                                        GL_KV_SCRATCH_ADDR, GL_KV_SCRATCH_ADDR + 256u, L.is_global,
                                        GL_KV_SCRATCH_ADDR + 512u);
                }
            }
        }
    }
    sync_chip();
    if (write_kv && (start_pos & 15u) != 0u) {
        // Phase 1 for odd slots of an unaligned start_pos (100% RMW-race-free across all 16-tok boundaries!)
        if (rank >= 96u && rank < 112u) {
            const uint32_t hk = (rank - 96u) >> 3;
            const uint32_t slot = (rank - 96u) & 7u;
            const uint32_t r_start = slot * 16u;
            if ((slot & 1u) != 0u && r_start < C) {
                const uint32_t r_end = (r_start + 16u < C) ? (r_start + 16u) : C;
                auto *kv_tmp = (uint16_t *)GL_KV_SCRATCH_ADDR;
                auto *tmp_k = (float *)GL_QKV_L1_ADDR;
                auto *tmp_v = (float *)(GL_QKV_L1_ADDR + 512u);
                float rcos_row[64], rsin_row[64];
                for (uint32_t rr = r_start; rr < r_end; ++rr) {
                    const uint32_t p = start_pos + rr;
                    const uint32_t lb = p >> 6;
                    const uint32_t tok_in_blk = p & 63u;
                    const uint32_t lnb = (rr >> 3) & 1u;
                    const uint32_t lr = rr & 7u;
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        const auto *sk = (const uint32_t *)(kRaw0L1 + (s * 2u + lnb) * 512u) + lr * 16u;
                        const auto *sv = (const uint32_t *)(kRaw1L1 + (s * 2u + lnb) * 512u) + lr * 16u;
                        auto *dk = (uint32_t *)tmp_k + s * 16u;
                        auto *dv = (uint32_t *)tmp_v + s * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) { dk[k] = sk[k]; dv[k] = sv[k]; }
                    }
                    if (L.is_global == 0u) {
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            const float *cs = rcos_all + s * 2048u + rr * 16u;
                            const float *sn = rsin_all + s * 2048u + rr * 16u;
                            for (uint32_t k = 0u; k < 16u; ++k) {
                                rcos_row[s * 16u + k] = cs[k];
                                rsin_row[s * 16u + k] = sn[k];
                            }
                        }
                    }
                    qk_norm_and_rope_128_nv(tmp_k, L.is_global, rcos_row, rsin_row);
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                        kv_tmp[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                        kv_tmp[128u + d] = gl_rv::f32_to_bf16(tmp_v[d]);
                    }
                    FENCE();
                    const uint32_t phys_blk = pt[lb];
                    const uint32_t kv_bank = phys_blk & 7u;
                    const uint32_t kv_local = phys_blk >> 3;
                    const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                    kv_write_tiled_1tok(c.dram_ch_noc0[kv_bank], c.dram_ch_noc1[kv_bank], blk_base, hk, tok_in_blk,
                                        GL_KV_SCRATCH_ADDR, GL_KV_SCRATCH_ADDR + 256u, L.is_global,
                                        GL_KV_SCRATCH_ADDR + 512u);
                }
            }
        }
        sync_chip();
    }

    // 3. 96-core 2-Wave Overlapped FlashAttention + 1x8 Column Multicast KV Streaming + Gate + 4-bank ACT write!
    if (rank < 96u) {
        const bool use_col_mcast = (c.num_cores == 120u);
        const uint32_t row = use_col_mcast ? (rank / 12u) : 0u;
        const uint32_t col = use_col_mcast ? (rank % 12u) : 0u;
        const uint32_t part = use_col_mcast ? (col >> 2) : (rank >> 5);
        const uint32_t hk = use_col_mcast ? ((col >> 1) & 1u) : ((rank & 31u) >> 4);
        const uint32_t qh = use_col_mcast ? ((hk << 4) | ((col & 1u) << 3) | row) : (rank & 31u);
        const uint32_t top_coord = use_col_mcast ? c.all_coords[col] : g_my_noc0;
        const uint32_t bot_coord = use_col_mcast ? c.all_coords[7u * 12u + col] : g_my_noc0;
        const uint32_t col_x = top_coord & 63u;
        const uint32_t col_y0 = (top_coord >> 6) & 63u;
        const uint32_t col_y1 = (bot_coord >> 6) & 63u;
        const uint32_t col_noc0 = col_x | (col_y1 << 6) | (col_x << 12) | (col_y0 << 18);
        const uint32_t col_noc1 = col_x | (col_y0 << 6) | (col_x << 12) | (col_y1 << 18);
        const uint32_t nb0 = p_nb0[part];
        const uint32_t my_nb = p_mynb[part];
        if (my_nb > 0u) {
            const uint32_t n_waves = (my_nb > 3u) ? 2u : 1u;
            uint32_t w_nb[2]{}, w_nb0[2]{}, w_rows[2]{}, w_C[2]{}, w_start_pos[2]{}, w_win_start[2]{};
            for (uint32_t w = 0u; w < n_waves; ++w) {
                w_nb[w] = (w == 0u) ? ((my_nb < 3u) ? my_nb : 3u) : (my_nb - 3u);
                w_nb0[w] = nb0 + w * 3u;
                w_rows[w] = w_nb[w] * 8u;
                const uint32_t r0_abs = w_nb0[w] * 8u;
                w_C[w] = (C > r0_abs) ? ((C - r0_abs < w_rows[w]) ? (C - r0_abs) : w_rows[w]) : 0u;
                w_start_pos[w] = start_pos + r0_abs;
                const uint32_t min_seq = w_start_pos[w] + 1u;
                w_win_start[w] = (L.is_global != 0u || min_seq <= GL_SWA_WINDOW) ? 0u : (min_seq - GL_SWA_WINDOW);
            }

            const uint32_t neg_inf_bits = gl_rv::f32_bits(-1e30f);
            constexpr uint32_t kv_head_b = GL_KV_HEAD_BYTES;
            constexpr uint32_t k_strip_b = 2176u;
            const uint32_t stag = rank & 7u;

            for (uint32_t w = 0u; w < n_waves; ++w) {
                const uint32_t ml_base = w ? kMlState1L1 : kMlState0L1;
                const uint32_t oa_base = kOAccL1 + w * 0x4000u;
                const uint32_t qt_base = kQTiledL1 + w * 0x2000u;
                if (w_C[w] == 0u) {
                    auto *mu32 = (uint32_t *)ml_base;
                    auto *lu32 = (uint32_t *)(ml_base + 0x0800u);
                    const uint32_t ml_words = w_rows[w] * 16u;
                    for (uint32_t i = 0u; i < ml_words; ++i) {
                        mu32[i] = neg_inf_bits;
                        lu32[i] = 0u;
                    }
                    auto *oa_u32 = (uint32_t *)oa_base;
                    const uint32_t oa_words = 8u * w_rows[w] * 16u;
                    for (uint32_t i = 0u; i < oa_words; ++i) oa_u32[i] = 0u;
                    continue;
                }
                const uint32_t w_max_seq = w_start_pos[w] + w_C[w];
                const uint32_t w_max_r_win =
                    (L.is_global != 0u || w_max_seq <= GL_SWA_WINDOW) ? 0u : (w_max_seq - GL_SWA_WINDOW);
                const uint32_t lb_lo = w_win_start[w] >> 6;
                const uint32_t lb_hi = (w_max_seq + 63u) >> 6;

                uint32_t int_lo = lb_hi, int_hi = lb_hi;
                if (w_C[w] == w_rows[w]) {
                    const uint32_t ilo = (w_max_r_win + 63u) >> 6;
                    const uint32_t ihi = (w_start_pos[w] + 1u) >> 6;
                    if (ilo < ihi && ihi <= lb_hi) {
                        int_lo = (ilo > lb_lo) ? ilo : lb_lo;
                        int_hi = ihi;
                    }
                }
                const uint32_t n_int = (int_hi > int_lo) ? (int_hi - int_lo) : 0u;
                if (n_int > 0u) {
                    constexpr uint32_t kColKvKReady = 0x06C000u; // 4 x 16 B
                    constexpr uint32_t kColKvVReady = 0x06C040u; // 4 x 16 B
                    constexpr uint32_t kColKvFree0  = 0x06C100u; // 8 x 16 B
                    constexpr uint32_t kColKvFree7  = 0x06C200u; // 8 x 16 B
                    constexpr uint32_t kColKvFlagTx = 0x06C300u; // 4 x 32 B
                    if (use_col_mcast) {
                        for (uint32_t s = 0u; s < 4u; ++s) {
                            ((volatile uint32_t *)(kColKvKReady + s * 16u))[0] = 0u;
                            ((volatile uint32_t *)(kColKvVReady + s * 16u))[0] = 0u;
                        }
                        for (uint32_t r = 0u; r < 8u; ++r) {
                            ((volatile uint32_t *)(kColKvFree0 + r * 16u))[0] = 0u;
                            ((volatile uint32_t *)(kColKvFree7 + r * 16u))[0] = 0u;
                        }
                        FENCE();
                        // Tiny 1x8 column barrier (~0.07 us) before streaming KV into the 4-slot ring!
                        const uint32_t bep = ++g_col_kv_ep;
                        if (row == 0u) {
                            ((volatile uint32_t *)(kColKvBarArrL1 + 0u))[0] = bep;
                            for (uint32_t r = 1u; r < 8u; ++r) {
                                volatile uint32_t *ap = (volatile uint32_t *)(kColKvBarArrL1 + r * 16u);
                                while (*ap < bep) {
                                    FENCE();
                                }
                            }
                            volatile uint32_t *gp = (volatile uint32_t *)kColKvBarGoL1;
                            gp[0] = bep; gp[1] = 0u; gp[2] = 0u; gp[3] = 0u;
                            FENCE();
                            noc_mcast_rect_16(kNoc0, col_noc0, kColKvBarGoL1);
                        } else {
                            volatile uint32_t *tx = (volatile uint32_t *)kColKvBarTxL1;
                            tx[0] = bep; tx[1] = 0u; tx[2] = 0u; tx[3] = 0u;
                            FENCE();
                            noc0_write_sync(top_coord, kColKvBarArrL1 + row * 16u, kColKvBarTxL1, 16u);
                            volatile uint32_t *gp = (volatile uint32_t *)kColKvBarGoL1;
                            while (*gp < bep) {
                                FENCE();
                            }
                            FENCE();
                        }
                    }

                    volatile GlMailbox &m = mb();
                    setup_mvmul_cfg(GL_WFMT_BFP8, 16u, false);
                    m.cmd = GL_WCMD_FA_LOOP;
                    m.num_strips = n_int;
                    m.num_sub = w_nb[w];
                    m.w_ring_slots = 4u;
                    m.w_ring_stride = kKvSlotStr;
                    m.w_base_l1 = kKvRingL1;
                    m.x_act_addr = qt_base;
                    m.vec_out = 0x06F000u;
                    m.out_base_l1 = oa_base;
                    m.vec_src1 = ml_base;
                    m.vec_stride1 = gl_rv::f32_bits(kAttnScale);
                    m.w_ready = 0u;
                    m.w_free = 0u;
                    FENCE();
                    const uint32_t seq = ++g_worker_seq;
                    m.go = seq;
                    FENCE();
                    while (m.sem_init_done != seq) {
                        FENCE();
                    }

                    if (use_col_mcast) {
                        const uint32_t col_stag = col & 7u;
                        const bool is_k_ldr = (row == 0u);
                        const bool is_v_ldr = (row == 7u);
                        uint32_t fed = 0u, sent_free = 0u, issued = 0u;
                        uint32_t wr1_cnt = PHYS_RD32(kNoc1WrAck);
                        auto flush_free = [&]() {
                            const uint32_t wf = m.w_free;
                            if (wf > sent_free) {
                                sent_free = wf;
                                const uint32_t tx_base = kColKvFlagTx + (wf & 3u) * 32u;
                                if (is_k_ldr) {
                                    ((volatile uint32_t *)(kColKvFree0 + 0u))[0] = wf;
                                } else {
                                    volatile uint32_t *tx = (volatile uint32_t *)tx_base;
                                    tx[0] = wf; tx[1] = 0u; tx[2] = 0u; tx[3] = 0u;
                                    FENCE();
                                    noc0_write_nb(top_coord, kColKvFree0 + row * 16u, tx_base, 16u);
                                }
                                if (is_v_ldr) {
                                    ((volatile uint32_t *)(kColKvFree7 + 7u * 16u))[0] = wf;
                                } else {
                                    volatile uint32_t *tx = (volatile uint32_t *)(tx_base + 16u);
                                    tx[0] = wf; tx[1] = 0u; tx[2] = 0u; tx[3] = 0u;
                                    FENCE();
                                    noc1_write_nb(bot_coord, kColKvFree7 + row * 16u, tx_base + 16u, 16u, wr1_cnt, 0u);
                                }
                            }
                        };
                        while (fed < n_int || ((is_k_ldr || is_v_ldr) && issued < n_int)) {
                            // 1. Advance m.w_ready whenever both K and V have landed in slot (fed & 3)
                            while (fed < n_int) {
                                const uint32_t sl = fed & 3u;
                                const uint32_t kr = ((volatile uint32_t *)(kColKvKReady + sl * 16u))[0];
                                const uint32_t vr = ((volatile uint32_t *)(kColKvVReady + sl * 16u))[0];
                                if (kr >= fed + 1u && vr >= fed + 1u) {
                                    ++fed;
                                    m.w_ready = fed;
                                    FENCE();
                                } else {
                                    break;
                                }
                            }
                            // 2. Report consumed slots to K leader (row 0) and V leader (row 7)
                            flush_free();
                            // 3. Column leaders read 1 KV half from DRAM and multicast across 1x8 column!
                            if ((is_k_ldr || is_v_ldr) && issued < n_int) {
                                bool can_issue = (issued < 4u);
                                if (!can_issue) {
                                    const uint32_t need_f = issued - 3u;
                                    const uint32_t farr = is_k_ldr ? kColKvFree0 : kColKvFree7;
                                    can_issue = true;
                                    for (uint32_t r = 0u; r < 8u; ++r) {
                                        if (((volatile uint32_t *)(farr + r * 16u))[0] < need_f) {
                                            can_issue = false;
                                            break;
                                        }
                                    }
                                }
                                if (can_issue) {
                                    const uint32_t sl = issued & 3u;
                                    const uint32_t lb = int_lo + ((issued + col_stag) % n_int);
                                    const uint32_t phys_blk = pt[lb];
                                    const uint32_t kv_bank = phys_blk & 7u;
                                    const uint32_t kv_local = phys_blk >> 3;
                                    const uint32_t blk_base =
                                        c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                                    const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
                                    const uint32_t buf_l1 = kKvRingL1 + sl * kKvSlotStr;
                                    if (is_k_ldr) {
                                        noc_read_and_mcast_rect(kNoc0, col_noc0, true, src_noc0,
                                                                blk_base + hk * kv_head_b, buf_l1, kv_head_b);
                                        volatile uint32_t *fp = (volatile uint32_t *)(kColKvKReady + sl * 16u);
                                        fp[0] = issued + 1u; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                                        FENCE();
                                        noc_mcast_rect_16(kNoc0, col_noc0, kColKvKReady + sl * 16u);
                                    } else {
                                        noc_read_and_mcast_rect(kNoc1, col_noc1, true, src_noc0,
                                                                blk_base + (2u + hk) * kv_head_b, buf_l1 + kKvVOff,
                                                                kv_head_b);
                                        volatile uint32_t *fp = (volatile uint32_t *)(kColKvVReady + sl * 16u);
                                        fp[0] = issued + 1u; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                                        FENCE();
                                        noc_mcast_rect_16(kNoc1, col_noc1, kColKvVReady + sl * 16u);
                                    }
                                    ++issued;
                                }
                            }
                        }
                        for (uint32_t r = 1u; r <= 4u; ++r) {
                            while (m.done[r] != seq) {
                                flush_free();
                                FENCE();
                            }
                        }
                        flush_free();
                        if (!is_k_ldr) noc0_wait_writes();
                        if (!is_v_ldr) noc1_wait_writes(wr1_cnt);
                    } else {
                        uint32_t issued = 0u, landed = 0u;
                        uint32_t iss_slot = 0u, lnd_slot = 0u;
                        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
                        uint32_t slot_rd_target[4]{};
                        while (landed < n_int) {
                            while (issued < n_int && (issued - landed) < 2u &&
                                   (issued < 4u || m.w_free > (issued - 4u))) {
                                const uint32_t lb = int_lo + ((issued + stag) % n_int);
                                const uint32_t phys_blk = pt[lb];
                                const uint32_t kv_bank = phys_blk & 7u;
                                const uint32_t kv_local = phys_blk >> 3;
                                const uint32_t blk_base =
                                    c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                                const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
                                const uint32_t buf_l1 = kKvRingL1 + iss_slot * kKvSlotStr;
                                const uint32_t tag = iss_slot;
                                noc0_read_raw(src_noc0, blk_base + hk * kv_head_b, buf_l1, kv_head_b, tag, 0u);
                                ++rd_issued;
                                noc0_read_raw(src_noc0, blk_base + (2u + hk) * kv_head_b, buf_l1 + kKvVOff, kv_head_b,
                                              tag, 1u);
                                ++rd_issued;
                                slot_rd_target[iss_slot] = rd_issued;
                                iss_slot = (iss_slot + 1u) & 3u;
                                ++issued;
                            }
                            while (landed < issued) {
                                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lnd_slot]) < 0 ||
                                    !noc_id_idle(kNoc0, lnd_slot)) {
                                    break;
                                }
                                ++landed;
                                m.w_ready = landed;
                                FENCE();
                                lnd_slot = (lnd_slot + 1u) & 3u;
                            }
                        }
                        for (uint32_t r = 1u; r <= 4u; ++r) {
                            while (m.done[r] != seq) {
                                FENCE();
                            }
                        }
                    }
                    g_mvmul_cfg_key = 0xFFFFFFFFu;
                    FENCE();
                } else {
                    auto *mu32 = (uint32_t *)ml_base;
                    auto *lu32 = (uint32_t *)(ml_base + 0x0800u);
                    const uint32_t ml_words = w_rows[w] * 16u;
                    for (uint32_t i = 0u; i < ml_words; ++i) {
                        mu32[i] = neg_inf_bits;
                        lu32[i] = 0u;
                    }
                    auto *oa_u32 = (uint32_t *)oa_base;
                    const uint32_t oa_words = 8u * w_rows[w] * 16u;
                    for (uint32_t i = 0u; i < oa_words; ++i) oa_u32[i] = 0u;
                    FENCE();
                }

                // Boundary / causal / partial blocks outside [int_lo..int_hi) (zero-copy Multi-Tile Q @ K^T!)
                auto scan_bnd_range = [&](uint32_t r_lo, uint32_t r_hi) {
                    const uint32_t nb_r = (r_hi > r_lo) ? (r_hi - r_lo) : 0u;
                    if (nb_r == 0u) return;
                    auto issue_bnd = [&](uint32_t idx, uint32_t buf_l1, uint32_t &out_b0, uint32_t &out_nt) {
                        const uint32_t lb = r_lo + ((idx + stag) % nb_r);
                        const uint32_t b0 = lb << 6;
                        const uint32_t b1 = b0 + 64u;
                        const uint32_t c_hi = (w_max_seq < b1) ? w_max_seq : b1;
                        const uint32_t nt = c_hi - b0;
                        const uint32_t k_bytes = ((nt + 15u) >> 4) * k_strip_b;
                        const uint32_t phys_blk = pt[lb];
                        const uint32_t kv_bank = phys_blk & 7u;
                        const uint32_t kv_local = phys_blk >> 3;
                        const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                        const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
                        noc0_read_kv_pair_nb2(src_noc0, blk_base + hk * kv_head_b, blk_base + (2u + hk) * kv_head_b,
                                              buf_l1, buf_l1 + kKvVOff, k_bytes, kv_head_b);
                        out_b0 = b0;
                        out_nt = nt;
                    };
                    uint32_t b0 = 0u, nt = 0u;
                    issue_bnd(0u, kKvRingL1, b0, nt);
                    for (uint32_t idx = 0u; idx < nb_r; ++idx) {
                        noc0_wait_kv_pair();
                        const uint32_t cur_buf = (idx & 1u) ? (kKvRingL1 + kKvSlotStr) : kKvRingL1;
                        uint32_t nxt_b0 = 0u, nxt_nt = 0u;
                        if (idx + 1u < nb_r) {
                            issue_bnd(idx + 1u, (idx & 1u) ? kKvRingL1 : (kKvRingL1 + kKvSlotStr), nxt_b0, nxt_nt);
                        }
                        pf64_fa_scan_block_fpu(qt_base, cur_buf, cur_buf + kKvVOff, nt, b0, w_C[w], w_nb[w],
                                               w_start_pos[w], L.is_global, oa_base, ml_base, n_int > 0u, true);
                        b0 = nxt_b0;
                        nt = nxt_nt;
                    }
                };
                if (n_int > 0u) {
                    scan_bnd_range(lb_lo, int_lo);
                    scan_bnd_range(int_hi, lb_hi);
                } else {
                    scan_bnd_range(lb_lo, lb_hi);
                }
            }

            // Normalize & gate each wave, then write directly from kRaw0L1 into MT layout [mb][lk][g][256B] (ZERO transpose!)
            constexpr uint32_t kInvLBcastL1 = 0x150400u;
            const uint32_t g_base = qh * 8u;
            const uint32_t kc = g_base >> 7;
            const uint32_t lt0 = g_base & 127u; // multiple of 8 -> all 8 ds share same half (lt0 >= 64)
            const uint32_t qh_k = (lt0 >= 64u) ? 1u : 0u;
            const uint32_t lk0 = qh_k ? (lt0 - 64u) : lt0;
            const uint32_t chunk_dram =
                c.scratch_dram_addr + GL_DSCR_PF_ACT + act_half * GL_PF_ACT_HALF_STRIDE + kc * 131072u;
            const uint32_t b_mb0 = (kc * 4u + qh_k) & 7u;
            const uint32_t b_mb1 = (kc * 4u + 2u + qh_k) & 7u;

            for (uint32_t w = 0u; w < n_waves; ++w) {
                const uint32_t wr = w_rows[w];
                const auto *l_state_f32 = (const float *)((w ? kMlState1L1 : kMlState0L1) + 0x0800u);
                auto *il_u32 = (uint32_t *)kInvLBcastL1;
                for (uint32_t r = 0u; r < wr; ++r) {
                    const float lv = l_state_f32[r * 16u];
                    const float inv_l = (r < w_C[w] && lv > 0.0f) ? gl_rv::fast_rcp(lv) : 0.0f;
                    const uint32_t ub = gl_rv::f32_bits(inv_l);
                    uint32_t *dst = il_u32 + r * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = ub;
                }
                FENCE();
                const uint32_t oa_addr = kOAccL1 + w * 0x4000u;
                const uint32_t gt_addr = kRaw1L1 + w * 0x4000u;
                run_local_vec(GL_VEC_O_SCALE_GATED_BF16, 8u, wr, oa_addr, gt_addr, kRaw0L1, 0u, kInvLBcastL1, 0u);

                const uint32_t wn = w_nb[w];
                const uint32_t w0 = w_nb0[w];
                const uint32_t w1 = w0 + wn;
                const uint32_t n0 = (w0 < 8u) ? (((w1 < 8u) ? w1 : 8u) - w0) : 0u;
                const uint32_t n1 = (w1 > 8u) ? (w1 - ((w0 > 8u) ? w0 : 8u)) : 0u;
                const uint32_t lnb1 = n0;
                const uint32_t g1_off = ((w0 > 8u) ? (w0 - 8u) : 0u) * 256u;
                uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
                for (uint32_t ds = 0u; ds < 8u; ++ds) {
                    const uint32_t lk = lk0 + ds;
                    const uint32_t ds_src = kRaw0L1 + ds * wn * 256u;
                    if (n0 > 0u) {
                        noc1_write_nb(c.dram_ch_noc1[b_mb0], chunk_dram + lk * 2048u + w0 * 256u, ds_src, n0 * 256u,
                                      wr_issued, b_mb0 & 3u);
                    }
                    if (n1 > 0u) {
                        noc1_write_nb(c.dram_ch_noc1[b_mb1], chunk_dram + lk * 2048u + g1_off, ds_src + lnb1 * 256u,
                                      n1 * 256u, wr_issued, b_mb1 & 3u);
                    }
                }
                noc1_wait_writes(wr_issued);
            }
        }
    }
    sync_chip();
}

[[gnu::noinline]] static void run_prefill_128() {
    const volatile GlDecCfg &c = cfg_ro();
    volatile GlDecCmd &cmd = cmd_rw();
    const uint32_t C_tot = cmd.m_rows;
    const uint32_t H = (C_tot + GL_PF_MAX_C - 1u) / GL_PF_MAX_C; // 1..4 halves of <=128 tok (up to 512 tok!)
    uint32_t h_C[GL_PF_MAX_H]{}, h_nb[GL_PF_MAX_H]{};
    for (uint32_t h = 0u; h < H; ++h) {
        const uint32_t rem = C_tot - h * GL_PF_MAX_C;
        h_C[h] = (rem > GL_PF_MAX_C) ? GL_PF_MAX_C : rem;
        h_nb[h] = (h_C[h] + 7u) >> 3;
    }
    const uint32_t start_pos = cmd.pos[0];
    const uint32_t ch = c.dram_bank;
    const bool write_kv = (cmd.flags & 1u) != 0u;
    const bool run_lmh = (cmd.flags & 2u) != 0u;
    const bool cap_taps = (cmd.flags & 32u) != 0u;

    uint32_t st_norm = 0u, st_qkvg = 0u, st_attn = 0u, st_o = 0u, st_gu = 0u, st_dn = 0u, st_lmh = 0u;

    // Reset X-ready, 1x8 column KV barrier, and per-rect X-buf release flags cleanly before entering layers!
    g_x_ready_ep = 0u;
    g_col_kv_ep = 0u;
    g_rect_done_ep = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) {
        ((volatile uint32_t *)(kColKvBarArrL1 + b * 16u))[0] = 0u;
    }
    ((volatile uint32_t *)kColKvBarGoL1)[0] = 0u;
    for (uint32_t i = 0u; i < 120u; ++i) {
        ((volatile uint32_t *)(kRectDoneL1 + i * 16u))[0] = 0u;
    }
    for (uint32_t b = 0u; b < 8u; ++b) {
        *(volatile uint32_t *)(kPf128XReadyL1 + b * 16u) = 0u;
    }
    FENCE();

    // 1. Load pt (and RoPE for H==1) ONCE!
    if (c.core_rank == 0u) {
        const uint32_t max_blk_needed = (start_pos + C_tot + 63u) >> 6;
        const uint32_t pt_bytes = ((max_blk_needed * 2u) + 63u) & ~63u;
        noc0_read_fast(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PAGE_TABLE, kPf128PtL1, pt_bytes);
        noc0_mcast_all(kPf128PtL1, kPf128PtL1, pt_bytes, false);
        if (H == 1u) {
            noc0_read_fast(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF512_ROPE, kPf128RopeCosL1, 32768u);
            noc0_read_fast(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF512_ROPE + GL_DSCR_PF512_ROPE_SIN_OFF,
                           kPf128RopeSinL1, 32768u);
            noc0_mcast_all(kPf128RopeCosL1, kPf128RopeCosL1, 32768u, false);
            noc0_mcast_all(kPf128RopeSinL1, kPf128RopeSinL1, 32768u, false);
        }
    }
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    auto resid_dram_addr = [&](uint32_t h) -> uint32_t {
        return c.scratch_dram_addr + GL_DSCR_PF512_RESID + (h * 16u + c.bank_sub) * 32768u;
    };
    auto save_resid_h = [&](uint32_t h) {
        if (H > 1u && n_dim > 0u) {
            const uint32_t tot = n_dim * h_nb[h] * 512u;
            const uint32_t d_addr = resid_dram_addr(h);
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            for (uint32_t off = 0u; off < tot; off += 16384u) {
                const uint32_t chunk = (tot - off > 16384u) ? 16384u : (tot - off);
                noc1_write_nb(c.dram_noc1, d_addr + off, kPf128ResidL1 + off, chunk, wr_issued, c.bank_sub & 3u);
            }
            noc1_wait_writes(wr_issued);
        }
    };

    // Load initial [C_tot][6656] FP32 embeddings into kPf128ResidL1, spill if H > 1, and run layer-0 norm_in directly!
    const uint32_t l_end = cmd.layer_start + cmd.layer_count;
    const uint32_t norm0_dram = (cmd.layer_count > 0u) ? layer_ro(cmd.layer_start).norm_in_dram : 0u;
    for (uint32_t h = 0u; h < H; ++h) {
        const uint32_t Ch = h_C[h];
        const uint32_t NBh = h_nb[h];
        const uint32_t h_tok0 = h * GL_PF_MAX_C;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        for (uint32_t i = 0u; i < n_dim; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            for (uint32_t nb = 0u; nb < NBh; ++nb) {
                const uint32_t r_base = nb * 8u;
                const uint32_t r_lim = (Ch - r_base < 8u) ? (Ch - r_base) : 8u;
                for (uint32_t r = 0u; r < r_lim; ++r) {
                    while ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6u) {
                    }
                    noc0_read_raw(c.dram0_noc0,
                                  c.scratch_dram_addr + GL_DSCR_PF512_X_IN + ((h_tok0 + r_base + r) * GL_DIM + g * 16u) * 4u,
                                  kPf128ResidL1 + ((i * NBh + nb) * 8u + r) * 64u, 64u, 8u, 0u);
                    ++rd_issued;
                }
            }
        }
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
        }
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0) {
        }
        while (!noc_id_idle(kNoc0, 8u)) {
        }
        FENCE();
        if (cmd.layer_count > 0u) {
            const uint32_t tn0 = wall_clock();
            pf128_rmsnorm((const float *)kPf128ResidL1, norm0_dram, 1e-5f, Ch, NBh, false, true, h,
                          GL_DSCR_PF_ACT, GL_PF_ACT_HALF_STRIDE, 0u, (H > 1u) ? resid_dram_addr(h) : 0u);
            st_norm += wall_clock() - tn0;
        } else {
            save_resid_h(h);
        }
    }
    sync_chip();

    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(GL_QKVG_SPB, q0, q1);
    const uint32_t q_max_all = (GL_QKVG_SPB + c.bank_workers - 1u) / c.bank_workers; // 5 on all 120 cores
    uint32_t p0 = 0u, p1 = 0u;
    my_bank_range(GL_INTER_SPB, p0, p1);
    const uint32_t n_pairs = p1 - p0;
    const uint32_t p_max_all = (GL_INTER_SPB + c.bank_workers - 1u) / c.bank_workers; // 11 on all 120 cores

    // Precompute multicast rect geometry for fast 4-rect dual-NOC RoPE reload on H > 1 SWA layers!
    const uint32_t pf_my_x = g_my_noc0 & 63u;
    const uint32_t pf_my_y = (g_my_noc0 >> 6) & 63u;
    uint32_t pf_rx0 = 0u, pf_ry0 = 0u, pf_rx1 = 0u, pf_ry1 = 0u;
    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1], x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        if (pf_my_x >= x0 && pf_my_x <= x1 && pf_my_y >= y0 && pf_my_y <= y1) {
            pf_rx0 = x0; pf_ry0 = y0; pf_rx1 = x1; pf_ry1 = y1;
            break;
        }
    }
    const bool pf_rect_multi = !(pf_rx0 == pf_rx1 && pf_ry0 == pf_ry1);
    const bool pf_am_tl = (pf_my_x == pf_rx0 && pf_my_y == pf_ry0);
    const bool pf_am_br = (pf_my_x == pf_rx1 && pf_my_y == pf_ry1);
    const uint32_t pf_rect_noc0 = pf_rx1 | (pf_ry1 << 6) | (pf_rx0 << 12) | (pf_ry0 << 18);
    const uint32_t pf_rect_noc1 = pf_rx0 | (pf_ry0 << 6) | (pf_rx1 << 12) | (pf_ry1 << 18);

    const uint32_t o_out_base = (H <= 4u) ? kPf128OutL1 : 0x10C000u; // 8 x 32 KiB = 256 KiB -> ends 0x14C000!

    for (uint32_t l = cmd.layer_start; l < l_end; ++l) {
        const volatile GlLayerDesc &L = layer_ro(l);

        // 1. (Input RMSNorm for layer l already completed in init or at end of layer l-1 while resid was hot in L1!)
        // 2. QKV+Gate: <= 5 strips/core -> ALWAYS 1 group even for BFP8 + H<=8 (8x40K=320K at 0x0FC000..0x14C000)!
        uint32_t t0 = wall_clock();
        const uint32_t qkvg_half_stride = (H > 1u) ? (q_max_all * 8192u) : 0u;
        const uint32_t qkvg_out_0 = (H == 1u) ? kPf128OutL1 : (H <= 4u) ? kPf128TempOutL1 : 0x0FC000u;
        pf_mvmul_multi_half(L.qkvg_dram, q0, q1, GL_DIM >> 4, L.qkvg_sb, L.attn_fmt, H, h_nb, qkvg_out_0,
                            qkvg_half_stride, 0u, kPf128TempOutL1, GL_DSCR_PF_ACT, GL_PF_ACT_HALF_STRIDE, true,
                            q_max_all);
        st_qkvg += wall_clock() - t0;

        // 3. Causal FlashAttention across H halves (h=0 writes KV before h=1 attends to it!)
        t0 = wall_clock();
        for (uint32_t h = 0u; h < H; ++h) {
            if (H > 1u && L.is_global == 0u) {
                const uint32_t rope_ep = ++g_x_ready_ep;
                if (pf_am_tl) {
                    noc_read_and_mcast_rect(kNoc0, pf_rect_noc0, pf_rect_multi, c.dram0_noc0,
                                            c.scratch_dram_addr + GL_DSCR_PF512_ROPE + h * 32768u, kPf128RopeCosL1,
                                            32768u);
                    volatile uint32_t *fp = (volatile uint32_t *)kPf128XReadyL1;
                    fp[0] = rope_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (pf_rect_multi) noc_mcast_rect_16(kNoc0, pf_rect_noc0, kPf128XReadyL1);
                }
                if (pf_am_br) {
                    noc_read_and_mcast_rect(kNoc1, pf_rect_noc1, pf_rect_multi, c.dram0_noc0,
                                            c.scratch_dram_addr + GL_DSCR_PF512_ROPE + GL_DSCR_PF512_ROPE_SIN_OFF +
                                                h * 32768u,
                                            kPf128RopeSinL1, 32768u);
                    volatile uint32_t *fp = (volatile uint32_t *)(kPf128XReadyL1 + 16u);
                    fp[0] = rope_ep; fp[1] = 0u; fp[2] = 0u; fp[3] = 0u;
                    FENCE();
                    if (pf_rect_multi) noc_mcast_rect_16(kNoc1, pf_rect_noc1, kPf128XReadyL1 + 16u);
                }
                for (uint32_t side = 0u; side < 2u; ++side) {
                    volatile uint32_t *fp = (volatile uint32_t *)(kPf128XReadyL1 + side * 16u);
                    while (*fp < rope_ep) {
                        FENCE();
                    }
                }
                FENCE();
            }
            pf128_run_attention(L, h_C[h], h_nb[h], start_pos + h * GL_PF_MAX_C, write_kv,
                                qkvg_out_0 + h * qkvg_half_stride, h);
        }
        st_attn += wall_clock() - t0;

        // 4. O_proj: <= 4 strips/core -> ALWAYS 1 group, BF16 X from pf128_run_attention -> o_out_base!
        t0 = wall_clock();
        pf_mvmul_multi_half(L.o_proj_dram, d0, d1, GL_Q_DIM >> 4, L.o_sb, L.attn_fmt, H, h_nb, o_out_base, 32768u, 0u,
                            kPf128TempOutL1, GL_DSCR_PF_ACT, GL_PF_ACT_HALF_STRIDE, false);
        st_o += wall_clock() - t0;

        // 5. Fused Post-attn norm (+resid+sumsq) + Pre-FF norm (-> BFP8 GL_DSCR_PF_ACT_ALT[0..H-1])!
        t0 = wall_clock();
        const uint32_t pf_ff_act_off = (H > 1u) ? GL_DSCR_PF_ACT_ALT : GL_DSCR_PF_ACT;
        const uint32_t pf_ff_act_str = (H > 1u) ? 0x80000u : GL_PF_ACT_HALF_STRIDE;
        pf128_rmsnorm_pair_multi_half(L.norm_post_attn_dram, 1e-8f, L.norm_pre_ff_dram, 1e-5f, H, h_C, h_nb,
                                      pf_ff_act_off, pf_ff_act_str, o_out_base);
        st_norm += wall_clock() - t0;

        // 6. MLP gate+up + 32-lane SFPU SwiGLU -> HW RNE PACR BFP8! (2 groups 6+5 pairs at H>1!)
        t0 = wall_clock();
        if (H == 1u) {
            const uint32_t NBh = h_nb[0];
            const bool has_mb1 = (NBh > 8u);
            pf_mvmul_multi_half(L.mlp_gu_dram, p0 * 2u, p1 * 2u, GL_DIM >> 4, L.gu_sb, L.mlp_fmt, 1u, h_nb,
                                kPf128OutL1, 0u, 0u, kPf128TempOutL1, GL_DSCR_PF_ACT, GL_PF_ACT_HALF_STRIDE, true,
                                p_max_all * 2u);
            const uint32_t gu_strip_bytes = NBh * 512u;
            const uint32_t out_pair_bytes = has_mb1 ? 2176u : 1088u;
            run_local_vec(GL_VEC_SWIGLU_BFP8, n_pairs, NBh * 8u, kPf128OutL1, kPf128OutL1 + gu_strip_bytes,
                          kPf128TempOutL1, 2u * gu_strip_bytes, 2u * gu_strip_bytes, out_pair_bytes);
            FENCE();
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                const uint32_t g = ch + 8u * (p0 + pi);
                const uint32_t kc = g >> 7;
                const uint32_t lt = g & 127u;
                const uint32_t first_t = kc * 128u;
                const uint32_t ct = (GL_INTER_STRIPS - first_t < 128u) ? (GL_INTER_STRIPS - first_t) : 128u;
                const uint32_t half_k = ct >> 1;
                const uint32_t qh = (lt >= half_k) ? 1u : 0u;
                const uint32_t lk = qh ? (lt - half_k) : lt;
                const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + kc * 131072u;
                const uint32_t pair_l1 = kPf128TempOutL1 + pi * out_pair_bytes;
                const uint32_t b0 = (kc * 4u + qh) & 7u;
                noc1_write_nb(c.dram_ch_noc1[b0], chunk_dram + lk * 1088u, pair_l1, 1088u, wr_issued, b0 & 3u);
                if (has_mb1) {
                    const uint32_t b1 = (kc * 4u + 2u + qh) & 7u;
                    noc1_write_nb(c.dram_ch_noc1[b1], chunk_dram + lk * 1088u, pair_l1 + 1088u, 1088u,
                                  wr_issued, b1 & 3u);
                }
            }
            noc1_wait_writes(wr_issued);
            sync_chip();
        } else {
            // H > 1: For BFP4 + H > 4 (up to 1,024 tok), run ALL H halves in ONE pass with gp_max=4 (3 groups of 4,4,3
            // pairs = 8,8,6 strips -> 2+2+2 = 6 n_blks, ZERO wasted FPU blocks, 1x weight reads instead of 2x!).
            // For H <= 4 (or BFP8 MLP), run passes of <= 4 halves with gp_max = 6 (BFP4) or 3 (BFP8).
            const bool mlp_is_bfp4 = (L.mlp_fmt == GL_WFMT_BFP4 || L.mlp_fmt == GL_WFMT_BFP4_NT);
            const bool gu_full_h8 = mlp_is_bfp4 && (H > 4u);
            const uint32_t gp_max = gu_full_h8 ? 4u : (mlp_is_bfp4 ? 6u : 3u);
            const uint32_t gu_h_step = gu_full_h8 ? H : 4u;
            const uint32_t gu_half_stride = gu_full_h8 ? 65536u : 98304u; // 8x64K=512K [0x0D5000..0x155000) or 4x96K=384K
            const uint32_t gu_out_base = gu_full_h8 ? 0x0D5000u : 0x0EC000u;
            constexpr uint32_t kGuTmpBufs[2] = {0x038000u, 0x040000u};
            for (uint32_t h_off = 0u; h_off < H; h_off += gu_h_step) {
                const uint32_t sub_H = (H - h_off < gu_h_step) ? (H - h_off) : gu_h_step;
                for (uint32_t gp0 = 0u; gp0 < p_max_all; gp0 += gp_max) {
                    const uint32_t gs0 = (gp0 < n_pairs) ? ((p0 + gp0) * 2u) : (p1 * 2u);
                    const uint32_t gp1 = (gp0 + gp_max < n_pairs) ? (gp0 + gp_max) : n_pairs;
                    const uint32_t g_pairs = (gp0 < n_pairs) ? (gp1 - gp0) : 0u;
                    pf_mvmul_multi_half(L.mlp_gu_dram, gs0, gs0 + g_pairs * 2u, GL_DIM >> 4, L.gu_sb, L.mlp_fmt, sub_H,
                                        h_nb + h_off, gu_out_base, gu_half_stride, 0u, kGuTmpBufs[0],
                                        GL_DSCR_PF_ACT_ALT + h_off * 0x80000u, 0x80000u, true, gp_max * 2u);
                    if (g_pairs > 0u) {
                        uint32_t wr_prev = 0u, wr_cur = PHYS_RD32(kNoc1WrAck);
                        auto launch_swi = [&](uint32_t sh_i) -> uint32_t {
                            const uint32_t h_i = h_off + sh_i;
                            const uint32_t nb_i = h_nb[h_i];
                            const uint32_t gsb = nb_i * 512u;
                            const uint32_t opb = (nb_i > 8u) ? 2176u : 1088u;
                            const uint32_t gh = gu_out_base + sh_i * gu_half_stride;
                            return launch_local_vec_async(GL_VEC_SWIGLU_BFP8, g_pairs, nb_i * 8u, gh, gh + gsb,
                                                          kGuTmpBufs[sh_i & 1u], 2u * gsb, 2u * gsb, opb);
                        };
                        uint32_t swi_seq = launch_swi(0u);
                        for (uint32_t sh = 0u; sh < sub_H; ++sh) {
                            const uint32_t h = h_off + sh;
                            const uint32_t NBh = h_nb[h];
                            const bool has_mb1 = (NBh > 8u);
                            const uint32_t out_pair_bytes = has_mb1 ? 2176u : 1088u;
                            const uint32_t tmp_l1 = kGuTmpBufs[sh & 1u];
                            wait_local_vec(swi_seq);
                            // Launch sh+1 SwiGLU async BEFORE issuing NOC1 writes for sh (100% overlap)!
                            if (sh + 1u < sub_H) {
                                if (sh >= 1u) {
                                    noc1_wait_writes(wr_prev);
                                }
                                swi_seq = launch_swi(sh + 1u);
                            }
                            wr_prev = wr_cur;
                            for (uint32_t pi = 0u; pi < g_pairs; ++pi) {
                                const uint32_t g = ch + 8u * (p0 + gp0 + pi);
                                const uint32_t kc = g >> 7;
                                const uint32_t lt = g & 127u;
                                const uint32_t first_t = kc * 128u;
                                const uint32_t ct =
                                    (GL_INTER_STRIPS - first_t < 128u) ? (GL_INTER_STRIPS - first_t) : 128u;
                                const uint32_t half_k = ct >> 1;
                                const uint32_t qh = (lt >= half_k) ? 1u : 0u;
                                const uint32_t lk = qh ? (lt - half_k) : lt;
                                const uint32_t chunk_dram =
                                    c.scratch_dram_addr + GL_DSCR_PF_ACT + h * GL_PF_ACT_HALF_STRIDE + kc * 131072u;
                                const uint32_t pair_l1 = tmp_l1 + pi * out_pair_bytes;
                                const uint32_t b0 = (kc * 4u + qh) & 7u;
                                noc1_write_nb(c.dram_ch_noc1[b0], chunk_dram + lk * 1088u, pair_l1, 1088u, wr_cur,
                                              b0 & 3u);
                                if (has_mb1) {
                                    const uint32_t b1 = (kc * 4u + 2u + qh) & 7u;
                                    noc1_write_nb(c.dram_ch_noc1[b1], chunk_dram + lk * 1088u, pair_l1 + 1088u,
                                                  1088u, wr_cur, b1 & 3u);
                                }
                            }
                        }
                        noc1_wait_writes(wr_cur);
                    }
                    sync_chip();
                }
            }
        }
        st_gu += wall_clock() - t0;

        // 7. MLP down: <= 4 strips/core -> ALWAYS 1 group, BFP8 X -> o_out_base!
        t0 = wall_clock();
        const uint32_t d_max_all = (GL_DIM_SPB + c.bank_workers - 1u) / c.bank_workers; // 4 on all 120 cores
        pf_mvmul_multi_half(L.mlp_down_dram, d0, d1, GL_INTER >> 4, L.down_sb, L.mlp_fmt, H, h_nb, o_out_base, 32768u,
                            0u, kPf128TempOutL1, GL_DSCR_PF_ACT, GL_PF_ACT_HALF_STRIDE, true, d_max_all);
        st_dn += wall_clock() - t0;

        // 8. Fused Post-FF norm (+resid+sumsq) + next-layer norm_in (-> BFP8 GL_DSCR_PF_ACT[0..H-1])!
        t0 = wall_clock();
        const bool has_next_l = (l + 1u < l_end);
        const uint32_t next_norm_in = has_next_l ? layer_ro(l + 1u).norm_in_dram : 0u;
        pf128_rmsnorm_pair_multi_half(L.norm_post_ff_dram, 1e-8f, next_norm_in, 1e-5f, H, h_C, h_nb,
                                      GL_DSCR_PF_ACT, GL_PF_ACT_HALF_STRIDE, o_out_base);
        st_norm += wall_clock() - t0;

        if (cap_taps && H == 1u && (l == 1u || l == 13u || l == 25u || l == 37u || l == 49u)) {
            const uint32_t ti = (l == 1u) ? 0u : (l == 13u) ? 1u : (l == 25u) ? 2u : (l == 37u) ? 3u : 4u;
            const uint32_t tap_base = c.scratch_dram_addr + GL_DSCR_PF_TAPS + ti * GL_DSCR_PF_TAP_STRIDE;
            const uint32_t Ch = h_C[0], NBh = h_nb[0];
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < n_dim; ++i) {
                const uint32_t g = ch + 8u * (d0 + i);
                for (uint32_t nb = 0u; nb < NBh; ++nb) {
                    const uint32_t r_base = nb * 8u;
                    const uint32_t r_lim = (Ch - r_base < 8u) ? (Ch - r_base) : 8u;
                    for (uint32_t r = 0u; r < r_lim; ++r) {
                        noc1_write_nb(c.dram0_noc1, tap_base + ((r_base + r) * GL_DIM + g * 16u) * 4u,
                                      kPf128ResidL1 + ((i * NBh + nb) * 8u + r) * 64u, 64u, wr_issued, 0u);
                    }
                }
            }
            noc1_wait_writes(wr_issued);
            sync_chip();
        }
    }

    // Final LM head on ONLY the last token of the last half (row h_C[H-1] - 1, ALREADY in kPf128ResidL1!)
    if (run_lmh) {
        uint32_t t0 = wall_clock();
        const uint32_t last_C = h_C[H - 1u];
        const uint32_t last_NB = h_nb[H - 1u];
        const uint32_t last_r = last_C - 1u;
        const uint32_t lnb = last_r >> 3;
        const uint32_t llr = last_r & 7u;
        auto *r1_dst = (float *)GL_RESID_SHARD_ADDR;
        const auto *r128_src = (const float *)kPf128ResidL1;
        for (uint32_t i = 0u; i < n_dim; ++i) {
            const float *s = r128_src + ((i * last_NB + lnb) * 8u + llr) * 16u;
            float *d = r1_dst + i * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) d[k] = s[k];
        }
        sharded_rmsnorm((const float *)GL_RESID_SHARD_ADDR, c.norm_final_dram, 1e-5f, 1u, 1u, false, true);

        uint32_t v0 = 0u, v1 = 0u;
        my_bank_range(GL_VOCAB_SPB, v0, v1);
        run_mvmul_range(c.lmhead_dram, v0, v1, GL_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, 1u);

        struct LocalTop1 {
            uint32_t id;
            float val;
            uint32_t pad[2];
        };
        auto *lt = (LocalTop1 *)GL_QKV_L1_ADDR;
        lt->id = 0u;
        lt->val = -1e30f;
        const bool dump_logits = (cmd.flags & 4u) != 0u;
        if (dump_logits) {
            for (uint32_t i = 0u; i < (v1 - v0); ++i) {
                const uint32_t g = ch + 8u * (v0 + i);
                const uint32_t tok_base = g * 16u;
                auto *rp = (float *)(GL_LOCAL_OUT_ADDR + i * 64u);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint32_t tid = tok_base + k;
                    if (tid < GL_VOCAB_SIZE) {
                        const float capped = kLogitSoftcap * gl_rv::fast_tanh(rp[k] * kLogitPreScale);
                        rp[k] = capped;
                        if (capped > lt->val) {
                            lt->val = capped;
                            lt->id = tid;
                        }
                    } else {
                        rp[k] = -1e30f;
                    }
                }
                if (tok_base < GL_VOCAB_SIZE) {
                    noc1_write_sync(c.dram0_noc1, c.scratch_dram_addr + GL_DSCR_LOGITS + tok_base * 4u, uint32_t(rp),
                                    64u, 0u);
                }
            }
        } else {
            int32_t best_ord = -0x7FFFFFFF;
            uint32_t best_id = 0u;
            uint32_t best_bits = 0xFF7FFFFFu;
            for (uint32_t i = 0u; i < (v1 - v0); ++i) {
                const uint32_t g = ch + 8u * (v0 + i);
                const uint32_t tok_base = g * 16u;
                const auto *rp = (const uint32_t *)(GL_LOCAL_OUT_ADDR + i * 64u);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint32_t tid = tok_base + k;
                    if (tid < GL_VOCAB_SIZE) {
                        const uint32_t u = rp[k];
                        const int32_t o = f32_ord_bits(u);
                        if (o > best_ord) {
                            best_ord = o;
                            best_id = tid;
                            best_bits = u;
                        }
                    }
                }
            }
            lt->id = best_id;
            lt->val = kLogitSoftcap * gl_rv::fast_tanh(gl_rv::bits_f32(best_bits) * kLogitPreScale);
        }
        FENCE();
        noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + c.core_rank * 16u, GL_QKV_L1_ADDR, 16u);
        sync_chip();

        if (c.core_rank == 0u) {
            uint32_t best_id = 0u;
            float best_val = -1e30f;
            for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                const auto *p = (const LocalTop1 *)(GL_REDUCE_BUF_ADDR + cr * 16u);
                if (p->val > best_val) {
                    best_val = p->val;
                    best_id = p->id;
                }
            }
            cmd.top1_token[0] = best_id;
            cmd.top1_logit[0] = best_val;
        }
        st_lmh += wall_clock() - t0;
    }

    if (c.core_rank == 0u) {
        cmd.stage_cycles[0] = st_norm;
        cmd.stage_cycles[1] = st_qkvg;
        cmd.stage_cycles[2] = st_attn;
        cmd.stage_cycles[3] = st_o;
        cmd.stage_cycles[4] = st_gu;
        cmd.stage_cycles[5] = st_dn;
        cmd.stage_cycles[6] = st_lmh;
    }
}

// ---- High-Concurrency B=9..32 Batched Decode (GL_CMD_DECODE_BATCH32) ----
// Reuses pf64_rmsnorm (SFPU) + pf64_mvmul_kchunked (1x GDDR6 weight stream across all 16..32 users!)
// + 120-core zero-merge GQA-8 pre-tiled FlashDecoding + optional parallel on-device Top-64!
constexpr uint32_t kB32PtL1   = GL_W_RING_ADDR + 0x94000u; // 64 KiB: up to 32 slots x 1024 blocks cached across 52L!
constexpr uint32_t kB32MetaL1 = GL_W_RING_ADDR + 0xA4000u; //  4 KiB: GlBatch32Meta cached across 52L!

[[gnu::noinline]] static void dec32_run_attention(const volatile GlLayerDesc &L, uint32_t m_rows, uint32_t NB, bool write_kv,
                                bool causal_pf, const uint16_t *cached_pt, uint32_t cached_pt_stride_u16) {
    const volatile GlDecCfg &c = cfg_ro();
    const auto *meta = (const GlBatch32Meta *)kB32MetaL1;
    const auto *rcos_all = (const float *)kPf64RopeCosL1;
    const auto *rsin_all = (const float *)kPf64RopeSinL1;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t nc = c.num_cores;
    const uint32_t strip_stride = NB * 512u;
    const uint32_t n_groups = m_rows * 4u; // 4 GQA-8 groups per slot (36..128)
    const bool multi_causal = (meta->num_slots > 0u);

    // Disjoint L1 scratch strictly below kPf64ResidL1 (0x80000): supports up to 64 rows (g_slot <= 2)!
    constexpr uint32_t kB32RawQ     = GL_W_RING_ADDR + 0x00000u; // 12 KiB: [g_slot<=2][8 q_in][128] FP32
    constexpr uint32_t kB32RawGate  = GL_W_RING_ADDR + 0x03000u; // 12 KiB: [g_slot<=2][8 ds][8 q_in][16] FP32
    constexpr uint32_t kB32RawK     = GL_W_RING_ADDR + 0x06000u; //  1 KiB (batched <=2 rows/core) or 8 KiB (causal_pf<=16)
    constexpr uint32_t kB32RawV     = GL_W_RING_ADDR + 0x06400u; //  1 KiB (batched <=2 rows/core)
    constexpr uint32_t kB32RawVPf   = GL_W_RING_ADDR + 0x08000u; //  8 KiB (causal_pf<=16, on cores 56..57)
    constexpr uint32_t kKvBuf0L1    = GL_W_RING_ADDR + 0x20000u; // 32 KiB: K_tiled + V_tiled
    constexpr uint32_t kKvBuf1L1    = GL_W_RING_ADDR + 0x28000u; // 32 KiB: K_tiled + V_tiled

    // 1. Scatter qkvg directly into contiguous head/strip layouts on GQA-8 owner cores & KV cores!
    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(GL_QKVG_SPB, q0, q1);
    for (uint32_t i = 0u; i < (q1 - q0); ++i) {
        const uint32_t g = ch + 8u * (q0 + i);
        const uint32_t src_l1 = GL_LOCAL_OUT_ADDR + i * strip_stride;
        if (g < 256u) {
            const uint32_t qh = g >> 3;
            const uint32_t d_in = g & 7u;
            const uint32_t grp_off = qh >> 3;
            const uint32_t q_in = qh & 7u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t grp = r * 4u + grp_off;
                const uint32_t dst_c = grp % nc;
                const uint32_t g_slot = grp / nc;
                const uint32_t row_l1 = src_l1 + r * 64u; // (nb*8 + lr)*64 == r*64!
                noc0_write_nb(c.all_coords[dst_c], kB32RawQ + (g_slot * 8u + q_in) * 512u + d_in * 64u, row_l1, 64u);
            }
        } else if (g < 272u) {
            const uint32_t hk = (g - 256u) >> 3;
            const uint32_t d_in = g & 7u;
            if (causal_pf && !multi_causal) {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    noc0_write_nb(c.all_coords[56u + hk], kB32RawK + r * 512u + d_in * 64u, src_l1 + r * 64u, 64u);
                }
            } else {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t r_sl = r >> 5;
                    noc0_write_nb(c.all_coords[56u + hk * 32u + (r & 31u)], kB32RawK + r_sl * 512u + d_in * 64u,
                                  src_l1 + r * 64u, 64u);
                }
            }
        } else if (g < 288u) {
            const uint32_t hk = (g - 272u) >> 3;
            const uint32_t d_in = g & 7u;
            if (causal_pf && !multi_causal) {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    noc0_write_nb(c.all_coords[56u + hk], kB32RawVPf + r * 512u + d_in * 64u, src_l1 + r * 64u, 64u);
                }
            } else {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t r_sl = r >> 5;
                    noc0_write_nb(c.all_coords[56u + hk * 32u + (r & 31u)], kB32RawV + r_sl * 512u + d_in * 64u,
                                  src_l1 + r * 64u, 64u);
                }
            }
        } else {
            const uint32_t qh = (g - 288u) >> 3;
            const uint32_t d_in = (g - 288u) & 7u;
            const uint32_t grp_off = qh >> 3;
            const uint32_t q_in = qh & 7u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t grp = r * 4u + grp_off;
                const uint32_t dst_c = grp % nc;
                const uint32_t g_slot = grp / nc;
                // Land Gate directly in [ds=0..7][q_in=0..7][16] matching kOAccL1 -> ZERO transpose!
                noc0_write_nb(c.all_coords[dst_c], kB32RawGate + g_slot * 4096u + (d_in * 8u + q_in) * 64u,
                              src_l1 + r * 64u, 64u);
            }
        }
    }
    if (write_kv && multi_causal && rank >= 56u && rank < 120u) {
        const uint32_t r_base_c = (rank - 56u) & 31u;
        for (uint32_t r = r_base_c; r < m_rows; r += 32u) {
            if (r == meta->slot_r0[meta->slot_id[r]]) {
                const uint32_t rc = meta->slot_rc[meta->slot_id[r]];
                const uint32_t fbase = GL_KV_SCRATCH_ADDR + 0x5800u + (r >> 5) * 512u;
                for (uint32_t sub = 1u; sub < rc; ++sub) {
                    *(volatile uint32_t *)(fbase + sub * 16u) = 0u;
                }
            }
        }
        FENCE();
    }
    noc0_wait_writes();
    sync_chip();

    auto read_pt_entry = [&](uint32_t r, uint32_t lb) -> uint16_t {
        if (cached_pt != nullptr) {
            return cached_pt[r * cached_pt_stride_u16 + lb];
        }
        auto *tmp = (uint16_t *)(GL_KV_SCRATCH_ADDR + 0x7F00u);
        const uint32_t byte_off = (r * meta->pt_stride_u16 + lb) * 2u;
        const uint32_t aligned = byte_off & ~15u;
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PAGE_TABLE + aligned, uint32_t(tmp), 16u);
        return tmp[(byte_off - aligned) >> 1];
    };

    // 2. Pre-Tiled KV Write OVERLAPPED with QK-Norm/RoPE!
    //    For multi_causal (B<=8 users x K causal rows), ALL 2*m_rows (<=64) cores pack 1 token in parallel ->
    //    send 320B to per-user leader (56 + hk*32 + r0) via lock-free flag -> 1 DRAM RMW per 16-tok strip!
    if (write_kv && multi_causal && rank >= 56u && rank < 120u) {
        const uint32_t hk = (rank - 56u) >> 5;
        const uint32_t r0_c = (rank - 56u) & 31u;
        for (uint32_t r = r0_c; r < m_rows; r += 32u) {
            const uint32_t r_sl = r >> 5;
            const uint32_t s = meta->slot_id[r];
            const uint32_t r_base = meta->slot_r0[s];
            const uint32_t rc = meta->slot_rc[s];
            const uint32_t sub = r - r_base;
            const uint32_t ldr_half = r_base >> 5;
            const uint32_t ldr_pre_base = GL_KV_SCRATCH_ADDR + ldr_half * 0x1800u; // 6 KiB/half (<=16*320=5.12 KiB)
            const uint32_t ldr_flag_base = GL_KV_SCRATCH_ADDR + 0x5800u + ldr_half * 512u;
            auto *tmp_k = (float *)(kB32RawK + r_sl * 512u);
            const auto *tmp_v = (const float *)(kB32RawV + r_sl * 512u);
            qk_norm_and_rope_128(tmp_k, L.is_global, rcos_all + r * 64u, rsin_all + r * 64u);
            uint16_t k_bf16[GL_HEAD_DIM], v_bf16[GL_HEAD_DIM];
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                k_bf16[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                v_bf16[d] = gl_rv::f32_to_bf16(tmp_v[d]);
            }
            const uint32_t local_pre = (sub == 0u) ? ldr_pre_base : (GL_KV_SCRATCH_ADDR + 0x3000u + r_sl * 512u);
            auto *ke = (uint8_t *)(local_pre + 0u);
            auto *ve = (uint8_t *)(local_pre + 8u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                pack_bfp8_row16_bf16(k_bf16 + d * 16u, ke[d], (uint8_t *)(local_pre + 16u + d * 16u));
                pack_bfp8_row16_bf16(v_bf16 + d * 16u, ve[d], (uint8_t *)(local_pre + 144u + d * 16u));
            }
            FENCE();
            if (sub > 0u) {
                const uint32_t lead_coord = c.all_coords[56u + hk * 32u + (r_base & 31u)];
                noc0_write_sync(lead_coord, ldr_pre_base + sub * 320u, local_pre, 320u);
                auto *flag_src = (uint32_t *)(GL_KV_SCRATCH_ADDR + 0x3600u);
                flag_src[0] = 1u; flag_src[1] = 0u; flag_src[2] = 0u; flag_src[3] = 0u;
                FENCE();
                noc0_write_sync(lead_coord, ldr_flag_base + sub * 16u, uint32_t(flag_src), 16u);
            } else {
                for (uint32_t f = 1u; f < rc; ++f) {
                    volatile uint32_t *fp = (volatile uint32_t *)(ldr_flag_base + f * 16u);
                    while (*fp == 0u) {
                        FENCE();
                    }
                }
                FENCE();
                uint32_t sub0 = 0u;
                while (sub0 < rc) {
                    const uint32_t p0 = meta->pos[r_base + sub0];
                    const uint32_t lb = p0 >> 6;
                    const uint32_t ks = (p0 & 63u) >> 4;
                    const uint32_t kr0 = p0 & 15u;
                    uint32_t sub1 = sub0 + 1u;
                    while (sub1 < rc && meta->pos[r_base + sub1] == p0 + (sub1 - sub0) &&
                           (meta->pos[r_base + sub1] >> 4) == (p0 >> 4)) {
                        ++sub1;
                    }
                    const uint32_t phys_blk = read_pt_entry(s, lb);
                    const uint32_t kv_bank = phys_blk & 7u;
                    const uint32_t kv_local = phys_blk >> 3;
                    const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                    kv_write_tiled_run_pre(c.dram_ch_noc0[kv_bank], c.dram_ch_noc1[kv_bank], blk_base, hk, ks, kr0,
                                           sub1 - sub0, ldr_pre_base + sub0 * 320u, GL_KV_SCRATCH_ADDR + 0x4000u);
                    sub0 = sub1;
                }
            }
        }
    } else if (write_kv && causal_pf && (rank == 56u || rank == 57u)) {
        const uint32_t hk = rank - 56u;
        auto *kv_tmp = (uint16_t *)GL_KV_SCRATCH_ADDR;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t pos = meta->pos[r];
            const uint32_t lb = pos >> 6;
            const uint32_t tok_in_blk = pos & 63u;
            const uint32_t phys_blk = read_pt_entry(0u, lb);
            const uint32_t kv_bank = phys_blk & 7u;
            const uint32_t kv_local = phys_blk >> 3;
            const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
            const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];

            auto *tmp_k = (float *)(kB32RawK + r * 512u);
            const auto *tmp_v = (const float *)(kB32RawVPf + r * 512u);
            qk_norm_and_rope_128(tmp_k, L.is_global, rcos_all + r * 64u, rsin_all + r * 64u);
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                kv_tmp[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                kv_tmp[128u + d] = gl_rv::f32_to_bf16(tmp_v[d]);
            }
            FENCE();
            kv_write_tiled_1tok(src_noc0, dst_noc1, blk_base, hk, tok_in_blk, GL_KV_SCRATCH_ADDR,
                                GL_KV_SCRATCH_ADDR + 256u, L.is_global, GL_KV_SCRATCH_ADDR + 512u);
        }
    } else if (write_kv && !causal_pf && rank >= 56u && rank < 120u) {
        const uint32_t hk = (rank - 56u) >> 5;
        const uint32_t r0_c = (rank - 56u) & 31u;
        for (uint32_t r = r0_c; r < m_rows; r += 32u) {
            const uint32_t r_sl = r >> 5;
            const uint32_t pos = meta->pos[r];
            const uint32_t lb = pos >> 6;
            const uint32_t tok_in_blk = pos & 63u;
            const uint32_t phys_blk = read_pt_entry(r, lb);
            const uint32_t kv_bank = phys_blk & 7u;
            const uint32_t kv_local = phys_blk >> 3;
            const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
            const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];

            auto *tmp_k = (float *)(kB32RawK + r_sl * 512u);
            const auto *tmp_v = (const float *)(kB32RawV + r_sl * 512u);
            qk_norm_and_rope_128(tmp_k, L.is_global, rcos_all + r * 64u, rsin_all + r * 64u);
            auto *kv_tmp = (uint16_t *)GL_KV_SCRATCH_ADDR;
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                kv_tmp[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                kv_tmp[128u + d] = gl_rv::f32_to_bf16(tmp_v[d]);
            }
            FENCE();
            kv_write_tiled_1tok(src_noc0, dst_noc1, blk_base, hk, tok_in_blk, GL_KV_SCRATCH_ADDR,
                                GL_KV_SCRATCH_ADDR + 256u, L.is_global, GL_KV_SCRATCH_ADDR + 512u);
        }
    }
    for (uint32_t grp = rank, g_slot = 0u; grp < n_groups; grp += nc, ++g_slot) {
        const uint32_t r = grp >> 2;
        float *qbase = (float *)(kB32RawQ + g_slot * 4096u);
        for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
            qk_norm_and_rope_128(qbase + q_in * GL_HEAD_DIM, L.is_global, rcos_all + r * 64u, rsin_all + r * 64u);
        }
    }
    sync_chip();

    // 3. 120-Core Zero-Merge Pre-Tiled GQA-8 FlashDecoding + SFPU Gate -> Direct 8-Bank GL_DSCR_PF_ACT!
    constexpr uint32_t kQTiledL1 = GL_LOCAL_OUT_ADDR + 0x0000u;
    constexpr uint32_t kOutMatL1 = GL_LOCAL_OUT_ADDR + 0x1000u;
    constexpr uint32_t kBcastL1  = GL_LOCAL_OUT_ADDR + 0x2000u;
    constexpr uint32_t kOAccL1   = GL_LOCAL_OUT_ADDR + 0x3000u;

    for (uint32_t grp = rank, g_slot = 0u; grp < n_groups; grp += nc, ++g_slot) {
        const uint32_t r = grp >> 2;
        const uint32_t hk = (grp >> 1) & 1u;
        const uint32_t hg = grp & 1u;
        const uint32_t seq = meta->seq_len[r];
        const uint32_t win_start = (L.is_global != 0u || seq <= GL_SWA_WINDOW) ? 0u : (seq - GL_SWA_WINDOW);

        auto *sts = (FaPartial *)GL_QKV_L1_ADDR;
        for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
            sts[q_in].m = -1e30f;
            sts[q_in].l = 0.0f;
        }
        auto *oa_u32 = (uint32_t *)kOAccL1;
        for (uint32_t i = 0u; i < 1024u; ++i) oa_u32[i] = 0u;

        const float *qbase = (const float *)(kB32RawQ + g_slot * 4096u);
        fa_pack_q_tiled_bf16(qbase, 8u, kQTiledL1);
        uint32_t r_win_lo[8], r_win_hi[8];
        for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
            r_win_lo[q_in] = win_start;
            r_win_hi[q_in] = seq;
        }

        constexpr uint32_t kv_head_b = GL_KV_HEAD_BYTES;
        constexpr uint32_t k_strip_b = 2176u;
        const uint32_t lb_start = win_start >> 6;
        const uint32_t lb_end = (seq + 63u) >> 6;
        const uint32_t n_blk = (seq > win_start) ? (lb_end - lb_start) : 0u;
        const uint32_t stag = rank & 7u;
        auto issue_blk_32 = [&](uint32_t step_idx, uint32_t buf_l1, uint32_t &out_b0, uint32_t &out_nt) {
            const uint32_t lb = lb_start + ((step_idx + stag) % n_blk);
            const uint32_t b0 = lb << 6;
            const uint32_t b1 = b0 + 64u;
            const uint32_t c_hi = (seq < b1) ? seq : b1;
            const uint32_t nt = c_hi - b0;
            const uint32_t k_bytes = ((nt + 15u) >> 4) * k_strip_b;
            const uint32_t pt_slot = multi_causal ? uint32_t(meta->slot_id[r]) : (causal_pf ? 0u : r);
            const uint32_t phys_blk = read_pt_entry(pt_slot, lb);
            const uint32_t kv_bank = phys_blk & 7u;
            const uint32_t kv_local = phys_blk >> 3;
            const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];
            noc0_read_kv_pair_nb2(src_noc0, blk_base + hk * kv_head_b, blk_base + (2u + hk) * kv_head_b, buf_l1,
                                  buf_l1 + 16384u, k_bytes, kv_head_b);
            out_b0 = b0;
            out_nt = nt;
        };
        if (n_blk > 0u) {
            uint32_t b0 = 0u, nt = 0u;
            issue_blk_32(0u, kKvBuf0L1, b0, nt);
            for (uint32_t step = 0u; step < n_blk; ++step) {
                noc0_wait_kv_pair();
                const uint32_t cur_buf = (step & 1u) ? kKvBuf1L1 : kKvBuf0L1;
                uint32_t nxt_b0 = 0u, nxt_nt = 0u;
                if (step + 1u < n_blk) {
                    issue_blk_32(step + 1u, (step & 1u) ? kKvBuf0L1 : kKvBuf1L1, nxt_b0, nxt_nt);
                }
                fa_scan_block_fpu_tiled(kQTiledL1, cur_buf, cur_buf + 16384u, nt, b0, 8u, L.is_global, kAttnScale,
                                        r_win_lo, r_win_hi, kOAccL1, sts);
                b0 = nxt_b0;
                nt = nxt_nt;
            }
        }

        // SFPU: O_acc *= inv_l, then RNE_BF16(O_acc * sigmoid(Gate)) -> kOutMatL1 [ds=0..7][q_in=0..7][16] BF16!
        auto *il_u32 = (uint32_t *)kBcastL1;
        for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
            const float inv_l = (sts[q_in].l > 0.0f) ? gl_rv::fast_rcp(sts[q_in].l) : 0.0f;
            const uint32_t ub = gl_rv::f32_bits(inv_l);
            uint32_t *dst = il_u32 + q_in * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dst[k] = ub;
        }
        FENCE();
        run_local_vec(GL_VEC_O_SCALE_GATED_BF16, 8u, 8u, kOAccL1, kB32RawGate + g_slot * 4096u, kOutMatL1, 0u,
                      kBcastL1, 0u);

        // Write 64 strips (32 B each) for slot r directly into 8-bank GL_DSCR_PF_ACT!
        const uint32_t nb = r >> 3;
        const uint32_t lr = r & 7u;
        const uint32_t base_g = hk * 128u + hg * 64u;
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            for (uint32_t q_in = 0u; q_in < 8u; ++q_in) {
                const uint32_t g = base_g + q_in * 8u + ds;
                const uint32_t kc = g >> 7;
                const uint32_t lt = g & 127u;
                const uint32_t first_t = kc * 128u;
                const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
                noc1_write_nb(c.dram_ch_noc1[kc & 7u], chunk_dram + (nb * 128u + lt) * 256u + lr * 32u,
                              kOutMatL1 + (ds * 8u + q_in) * 32u, 32u, wr_issued, kc & 3u);
            }
        }
        noc1_wait_writes(wr_issued);
    }
    sync_chip();
}

[[gnu::noinline]] static void run_decode_batch32() {
    const volatile GlDecCfg &c = cfg_ro();
    volatile GlDecCmd &cmd = cmd_rw();
    const uint32_t m_rows = cmd.m_rows; // 1..32 (normally 9..32)
    const uint32_t NB = (m_rows + 7u) >> 3; // 1..4
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const bool write_kv = (cmd.flags & 1u) != 0u;
    const bool run_lmh = (cmd.flags & 2u) != 0u;
    const bool causal_pf = (cmd.flags & 16u) != 0u;
    const bool cap_taps = (cmd.flags & 32u) != 0u;
    const bool want_top64 = (cmd.flags & 64u) != 0u;

    uint32_t st_norm = 0u, st_qkvg = 0u, st_attn = 0u, st_o = 0u, st_gu = 0u, st_dn = 0u, st_lmh = 0u;

    // Reset X-ready, 1x8 column KV barrier, and per-rect X-buf release flags cleanly before entering layers!
    g_x_ready_ep = 0u;
    g_col_kv_ep = 0u;
    g_rect_done_ep = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) {
        ((volatile uint32_t *)(kColKvBarArrL1 + b * 16u))[0] = 0u;
    }
    ((volatile uint32_t *)kColKvBarGoL1)[0] = 0u;
    for (uint32_t i = 0u; i < 120u; ++i) {
        ((volatile uint32_t *)(kRectDoneL1 + i * 16u))[0] = 0u;
    }
    for (uint32_t b = 0u; b < 8u; ++b) {
        *(volatile uint32_t *)(kPf64XReadyL1 + b * 16u) = 0u;
    }
    FENCE();

    // 1. Core 0 reads & mcasts GlBatch32Meta + RoPE cos/sin + compact page tables ONCE for all 52 layers!
    if (rank == 0u) {
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_B32_META, kB32MetaL1, sizeof(GlBatch32Meta));
        const uint32_t rope_bytes = m_rows * 64u * 4u;
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_ROPE, kPf64RopeCosL1, rope_bytes);
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, kPf64RopeSinL1,
                       rope_bytes);
        noc0_mcast_all(kB32MetaL1, kB32MetaL1, sizeof(GlBatch32Meta), false);
        noc0_mcast_all(kPf64RopeCosL1, kPf64RopeCosL1, rope_bytes, false);
        noc0_mcast_all(kPf64RopeSinL1, kPf64RopeSinL1, rope_bytes, false);
    }
    sync_chip();

    auto *meta = (GlBatch32Meta *)kB32MetaL1;
    uint32_t max_blk_needed = 1u;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const uint32_t b = (meta->seq_len[r] + 63u) >> 6;
        if (b > max_blk_needed) max_blk_needed = b;
    }
    const bool multi_causal = (meta->num_slots > 0u);
    const uint32_t pt_rows = multi_causal ? meta->num_slots : (causal_pf ? 1u : m_rows);
    const uint32_t pt_row_bytes = ((max_blk_needed * 2u) + 63u) & ~63u;
    const uint16_t *cached_pt = nullptr;
    uint32_t cached_pt_stride_u16 = pt_row_bytes >> 1;
    if (pt_rows * pt_row_bytes <= 65536u) {
        if (rank == 0u) {
            const uint32_t dram_stride_bytes = meta->pt_stride_u16 * 2u;
            for (uint32_t r = 0u; r < pt_rows; ++r) {
                noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PAGE_TABLE + r * dram_stride_bytes,
                               kB32PtL1 + r * pt_row_bytes, pt_row_bytes);
            }
            noc0_mcast_all(kB32PtL1, kB32PtL1, pt_rows * pt_row_bytes, false);
        }
        sync_chip();
        cached_pt = (const uint16_t *)kB32PtL1;
    }

    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        for (uint32_t nb = 0u; nb < NB; ++nb) {
            const uint32_t r_base = nb * 8u;
            const uint32_t r_lim = (m_rows - r_base < 8u) ? (m_rows - r_base) : 8u;
            for (uint32_t r = 0u; r < r_lim; ++r) {
                noc0_read_sync(c.dram0_noc0,
                               c.scratch_dram_addr + GL_DSCR_PF_X_IN + ((r_base + r) * GL_DIM + g * 16u) * 4u,
                               kPf64ResidL1 + ((i * NB + nb) * 8u + r) * 64u, 64u);
            }
        }
    }
    sync_chip();

    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(GL_QKVG_SPB, q0, q1);
    uint32_t p0 = 0u, p1 = 0u;
    my_bank_range(GL_INTER_SPB, p0, p1);

    const uint32_t l_end = cmd.layer_start + cmd.layer_count;
    if (cmd.layer_count > 0u) {
        uint32_t tn0 = wall_clock();
        pf64_rmsnorm((const float *)kPf64ResidL1, layer_ro(cmd.layer_start).norm_in_dram, 1e-5f, m_rows, NB, false,
                     true);
        st_norm += wall_clock() - tn0;
    }
    for (uint32_t l = cmd.layer_start; l < l_end; ++l) {
        const volatile GlLayerDesc &L = layer_ro(l);

        uint32_t t0 = wall_clock();
        pf64_mvmul_kchunked(L.qkvg_dram, q0, q1, GL_DIM >> 4, L.qkvg_sb, L.attn_fmt, NB);
        st_qkvg += wall_clock() - t0;

        t0 = wall_clock();
        dec32_run_attention(L, m_rows, NB, write_kv, causal_pf, cached_pt, cached_pt_stride_u16);
        st_attn += wall_clock() - t0;

        t0 = wall_clock();
        pf64_mvmul_kchunked(L.o_proj_dram, d0, d1, GL_Q_DIM >> 4, L.o_sb, L.attn_fmt, NB);
        st_o += wall_clock() - t0;

        t0 = wall_clock();
        pf64_rmsnorm_pair((const float *)GL_LOCAL_OUT_ADDR, L.norm_post_attn_dram, 1e-8f, L.norm_pre_ff_dram, 1e-5f,
                          m_rows, NB);
        st_norm += wall_clock() - t0;

        t0 = wall_clock();
        pf64_mvmul_kchunked(L.mlp_gu_dram, p0 * 2u, p1 * 2u, GL_DIM >> 4, L.gu_sb, L.mlp_fmt, NB);
        const uint32_t n_pairs = p1 - p0;
        const uint32_t gu_strip_bytes = NB * 512u;
        const uint32_t out_pair_bytes = NB * 256u;
        run_local_vec(GL_VEC_SWIGLU_BF16, n_pairs, NB * 8u, GL_LOCAL_OUT_ADDR, GL_LOCAL_OUT_ADDR + gu_strip_bytes,
                      GL_QKV_L1_ADDR, 2u * gu_strip_bytes, 2u * gu_strip_bytes, out_pair_bytes);
        if (m_rows < NB * 8u) {
            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                auto *z = (uint32_t *)(GL_QKV_L1_ADDR + pi * out_pair_bytes + m_rows * 32u);
                const uint32_t nw = (NB * 8u - m_rows) * 8u;
                for (uint32_t k = 0u; k < nw; ++k) z[k] = 0u;
            }
        }
        FENCE();
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
            const uint32_t g = ch + 8u * (p0 + pi);
            const uint32_t kc = g >> 7;
            const uint32_t lt = g & 127u;
            const uint32_t first_t = kc * 128u;
            const uint32_t ct = (GL_INTER_STRIPS - first_t < 128u) ? (GL_INTER_STRIPS - first_t) : 128u;
            const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
            const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
            const uint32_t pair_l1 = GL_QKV_L1_ADDR + pi * out_pair_bytes;
            for (uint32_t nb = 0u; nb < NB; ++nb) {
                noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, pair_l1 + nb * 256u, 256u, wr_issued,
                              kc & 3u);
            }
        }
        noc1_wait_writes(wr_issued);
        sync_chip();
        st_gu += wall_clock() - t0;

        t0 = wall_clock();
        pf64_mvmul_kchunked(L.mlp_down_dram, d0, d1, GL_INTER >> 4, L.down_sb, L.mlp_fmt, NB);
        st_dn += wall_clock() - t0;

        t0 = wall_clock();
        const uint32_t next_norm_dram =
            (l + 1u < l_end) ? layer_ro(l + 1u).norm_in_dram : (run_lmh ? c.norm_final_dram : 0u);
        pf64_rmsnorm_pair((const float *)GL_LOCAL_OUT_ADDR, L.norm_post_ff_dram, 1e-8f, next_norm_dram, 1e-5f,
                          m_rows, NB);
        st_norm += wall_clock() - t0;

        if (cap_taps && (l == 1u || l == 13u || l == 25u || l == 37u || l == 49u)) {
            const uint32_t ti = (l == 1u) ? 0u : (l == 13u) ? 1u : (l == 25u) ? 2u : (l == 37u) ? 3u : 4u;
            const uint32_t tap_base = c.scratch_dram_addr + GL_DSCR_PF_TAPS + ti * GL_DSCR_PF_TAP_STRIDE;
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < n_dim; ++i) {
                const uint32_t g = ch + 8u * (d0 + i);
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    noc1_write_nb(c.dram0_noc1, tap_base + (r * GL_DIM + g * 16u) * 4u,
                                  kPf64ResidL1 + (i * NB * 8u + r) * 64u, 64u, wr_issued, 0u);
                }
            }
            noc1_wait_writes(wr_issued);
        }
    }

    // Final Norm (already fused into last layer's post_ff when layer_count > 0!) + Chunked LM Head
    if (run_lmh) {
        uint32_t t0 = wall_clock();
        if (cmd.layer_count == 0u) {
            pf64_rmsnorm((const float *)kPf64ResidL1, c.norm_final_dram, 1e-5f, m_rows, NB, false, true);
        }

        int32_t best_ord[GL_MAX_M32];
        uint32_t best_id[GL_MAX_M32];
        uint32_t best_bits[GL_MAX_M32];
        for (uint32_t r = 0u; r < m_rows; ++r) {
            best_ord[r] = -0x7FFFFFFF;
            best_id[r] = 0u;
            best_bits[r] = 0xFF7FFFFFu;
        }
        auto *t8_ord = (int32_t *)(GL_QKV_L1_ADDR + 0x0000u);   // 64 * 8 * 4 = 2 KiB
        auto *t8_id = (uint32_t *)(GL_QKV_L1_ADDR + 0x0800u);   // 2 KiB
        auto *t8_bits = (uint32_t *)(GL_QKV_L1_ADDR + 0x1000u); // 2 KiB
        int32_t t8_min_ord[GL_MAX_M32];
        uint32_t t8_min_idx[GL_MAX_M32];
        if (want_top64) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                t8_min_ord[r] = -0x7FFFFFFF;
                t8_min_idx[r] = 0u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    t8_ord[r * 8u + j] = -0x7FFFFFFF;
                    t8_id[r * 8u + j] = 0u;
                    t8_bits[r * 8u + j] = 0xFF7FFFFFu;
                }
            }
        }

        uint32_t v0 = 0u, v1 = 0u;
        my_bank_range(GL_VOCAB_SPB, v0, v1);
        const uint32_t max_lmh_chunk = (NB > 4u) ? 24u : 48u; // <= 98,304 B <= 112 KiB!
        const uint32_t n_v = v1 - v0;
        const uint32_t lmh_strip_stride = NB * 512u;
        for (uint32_t off = 0u; off < n_v; off += max_lmh_chunk) {
            const uint32_t cnt = (n_v - off < max_lmh_chunk) ? (n_v - off) : max_lmh_chunk;
            pf64_mvmul_kchunked(c.lmhead_dram, v0 + off, v0 + off + cnt, GL_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, NB);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t g = ch + 8u * (v0 + off + i);
                const uint32_t tok_base = g * 16u;
                const uint32_t strip_l1 = GL_LOCAL_OUT_ADDR + i * lmh_strip_stride;
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const auto *ru = (const uint32_t *)(strip_l1 + r * 64u);
                    int32_t bo = best_ord[r];
                    uint32_t bi = best_id[r];
                    uint32_t bb = best_bits[r];
                    int32_t cur_min = want_top64 ? t8_min_ord[r] : 0x7FFFFFFF;
                    uint32_t cur_min_i = want_top64 ? t8_min_idx[r] : 0u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t tid = tok_base + k;
                        if (tid < GL_VOCAB_SIZE) {
                            const uint32_t u = ru[k];
                            const int32_t o = f32_ord_bits(u);
                            if (o > bo) { bo = o; bi = tid; bb = u; }
                            if (want_top64 && o > cur_min) {
                                t8_ord[r * 8u + cur_min_i] = o;
                                t8_id[r * 8u + cur_min_i] = tid;
                                t8_bits[r * 8u + cur_min_i] = u;
                                int32_t nm = t8_ord[r * 8u];
                                uint32_t ni = 0u;
                                for (uint32_t j = 1u; j < 8u; ++j) {
                                    if (t8_ord[r * 8u + j] < nm) { nm = t8_ord[r * 8u + j]; ni = j; }
                                }
                                cur_min = nm;
                                cur_min_i = ni;
                            }
                        }
                    }
                    best_ord[r] = bo;
                    best_id[r] = bi;
                    best_bits[r] = bb;
                    if (want_top64) {
                        t8_min_ord[r] = cur_min;
                        t8_min_idx[r] = cur_min_i;
                    }
                }
            }
        }
        sync_chip();

        // Parallel Top-1 (and optional Top-64) reduce across Cores 0..m_rows-1!
        struct LocalTop1 {
            uint32_t id;
            float val;
            uint32_t pad[2];
        };
        auto *lt1 = (LocalTop1 *)(GL_QKV_L1_ADDR + 0x1800u);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            lt1[r].id = best_id[r];
            lt1[r].val = kLogitSoftcap * gl_rv::fast_tanh(gl_rv::bits_f32(best_bits[r]) * kLogitPreScale);
        }
        if (want_top64) {
            auto *t8_out = (GlTop16Entry *)(GL_QKV_L1_ADDR + 0x2000u);
            for (uint32_t r = 0u; r < m_rows; ++r) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    t8_out[r * 8u + j].id = t8_id[r * 8u + j];
                    t8_out[r * 8u + j].val =
                        kLogitSoftcap * gl_rv::fast_tanh(gl_rv::bits_f32(t8_bits[r * 8u + j]) * kLogitPreScale);
                }
            }
        }
        FENCE();
        for (uint32_t r = 0u; r < m_rows; ++r) {
            noc0_write_nb(c.all_coords[r], GL_W_RING_ADDR + 0x00000u + rank * 16u,
                          GL_QKV_L1_ADDR + 0x1800u + r * 16u, 16u);
            if (want_top64) {
                noc0_write_nb(c.all_coords[r], GL_W_RING_ADDR + 0x04000u + rank * 64u,
                              GL_QKV_L1_ADDR + 0x2000u + r * 64u, 64u);
            }
        }
        noc0_wait_writes();
        sync_chip();

        if (rank < m_rows) {
            uint32_t win_id = 0u;
            float win_val = -1e30f;
            for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                const auto *p = (const LocalTop1 *)(GL_W_RING_ADDR + 0x00000u + cr * 16u);
                if (p->val > win_val) {
                    win_val = p->val;
                    win_id = p->id;
                }
            }
            auto *res1 = (LocalTop1 *)(GL_QKV_L1_ADDR + 0x1800u);
            res1->id = win_id;
            res1->val = win_val;
            FENCE();
            noc0_write_sync(c.lead_noc0, GL_REDUCE_BUF_ADDR + rank * 16u, GL_QKV_L1_ADDR + 0x1800u, 16u);

            if (want_top64) {
                const uint32_t n_cand = c.num_cores * 8u;
                auto *cands = (GlTop16Entry *)(GL_W_RING_ADDR + 0x04000u);
                auto *top64 = (GlTop16Entry *)(GL_QKV_L1_ADDR + 0x3000u);
                for (uint32_t k = 0u; k < GL_TOP_SAMPLE_K; ++k) {
                    uint32_t best_j = 0u;
                    float best_v = -1e30f;
                    for (uint32_t j = 0u; j < n_cand; ++j) {
                        if (cands[j].val > best_v) {
                            best_v = cands[j].val;
                            best_j = j;
                        }
                    }
                    top64[k] = cands[best_j];
                    cands[best_j].val = -1e30f;
                }
                FENCE();
                noc1_write_sync(c.dram0_noc1,
                                c.scratch_dram_addr + GL_DSCR_TOP_OUT + rank * (GL_TOP_SAMPLE_K * 8u),
                                GL_QKV_L1_ADDR + 0x3000u, GL_TOP_SAMPLE_K * 8u, 0u);
            }
        }
        sync_chip();

        if (rank == 0u) {
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const auto *p = (const LocalTop1 *)(GL_REDUCE_BUF_ADDR + r * 16u);
                meta->top1_token[r] = p->id;
                meta->top1_logit[r] = p->val;
            }
            FENCE();
            noc1_write_sync(c.dram0_noc1, c.scratch_dram_addr + GL_DSCR_B32_META, kB32MetaL1, sizeof(GlBatch32Meta),
                            0u);
        }
        st_lmh += wall_clock() - t0;
    }

    if (rank == 0u) {
        cmd.stage_cycles[0] = st_norm;
        cmd.stage_cycles[1] = st_qkvg;
        cmd.stage_cycles[2] = st_attn;
        cmd.stage_cycles[3] = st_o;
        cmd.stage_cycles[4] = st_gu;
        cmd.stage_cycles[5] = st_dn;
        cmd.stage_cycles[6] = st_lmh;
    }
}

// ---- DFlash-2 Block-Size-16 (m_rows in 9..16, NB = 2) 5-Layer Drafter + On-Device Top-16 ----
constexpr uint32_t kDf16HNormL1  = GL_W_RING_ADDR + 0x84000u; // 16 KiB: [n_dim<=4][64][16] FP32
constexpr uint32_t kDf16DynFinL1 = GL_W_RING_ADDR + 0x88000u; //  2 KiB: [n_dim<=4][2][64] FP32 (disjoint from RopeCos 0x8A000!)

static void dflash_compute_hnorm_16(uint32_t m_rows, uint32_t n_dim) {
    const auto *resid = (const float *)kPf64ResidL1;
    const auto *ir = (const float *)kPf64InvRmsL1;
    const auto *nw = (const float *)GL_NORM_SHARD_ADDR;
    auto *h_norm = (float *)kDf16HNormL1;
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const float *wp = nw + i * 16u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float inv = ir[r];
            const float *src = resid + (i * 16u + r) * 16u;
            float *dst = h_norm + (i * 16u + r) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k] * inv * wp[k];
        }
    }
}

static void dflash_conv_prepare_16(uint32_t proj_dram, uint32_t base_dram, uint32_t proj_sb, uint32_t proj_fmt,
                                   uint32_t m_rows) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t ch = c.dram_bank;
    constexpr uint32_t NB = 2u;
    constexpr uint32_t out_stride = NB * 512u; // 1024 B
    constexpr uint32_t kDynBufL1 = GL_W_RING_ADDR + 0x50000u; // 104 * 1024 = 104 KiB (ends +0x6A000 < +0x80000)

    uint32_t p0 = 0u, p1 = 0u;
    my_bank_range(GL_DFLASH_CONV_SPB, p0, p1);
    pf64_mvmul_kchunked(proj_dram, p0, p1, GL_DIM >> 4, proj_sb, proj_fmt, NB);

    for (uint32_t i = 0u; i < (p1 - p0); ++i) {
        const uint32_t g = ch + 8u * (p0 + i);
        noc0_write_nb(c.lead_noc0, kDynBufL1 + g * out_stride, GL_LOCAL_OUT_ADDR + i * out_stride, out_stride);
    }
    noc0_wait_writes();
    sync_chip();
    if (c.core_rank == 0u) {
        noc0_mcast_all(kDynBufL1, kDynBufL1, 104u * out_stride, false);
    }
    sync_chip();

    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;
    const auto *h_norm = (const float *)kDf16HNormL1;
    auto *dyn_fin = (float *)kDf16DynFinL1;
    auto *base_tmp = (float *)(GL_QKV_L1_ADDR + 0x1000u);
    auto *tile_buf = (uint16_t *)GL_QKV_L1_ADDR; // [n_dim<=4][NB=2][8][16] BF16 = <= 2 KiB

    auto read_dyn = [&](uint32_t phase, uint32_t off, uint32_t g, uint32_t r) -> float {
        const uint32_t idx = ((phase * 2u + off) * GL_DIM_STRIPS) + g;
        const uint32_t s = idx >> 4;
        const uint32_t lane = idx & 15u;
        return ((const float *)(kDynBufL1 + s * out_stride))[r * 16u + lane];
    };

    uint32_t b_rd = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, base_dram + (0u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u), 64u, 4u, 0u);
        noc0_read_raw(c.dram0_noc0, base_dram + (1u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u + 16u), 64u, 4u, 0u);
        b_rd += 2u;
    }
    if (n_dim > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - b_rd) < 0 || !noc_id_idle(kNoc0, 4u)) {}
        FENCE();
    }

    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        const float *b0 = base_tmp + i * 32u;
        const float *b1 = b0 + 16u;

        for (uint32_t r = 0u; r < m_rows; ++r) {
            dyn_fin[(i * 2u + 0u) * 16u + r] = read_dyn(1u, 0u, g, r);
            dyn_fin[(i * 2u + 1u) * 16u + r] = read_dyn(1u, 1u, g, r);
        }

        uint16_t *strip_dst = tile_buf + i * (NB * 128u);
        for (uint32_t r = 0u; r < 16u; ++r) {
            uint16_t *dst = strip_dst + r * 16u;
            if (r < m_rows) {
                const float d0v = read_dyn(0u, 0u, g, r);
                const float d1v = (r > 0u) ? read_dyn(0u, 1u, g, r) : 0.0f;
                const float *cur_h = h_norm + (i * 16u + r) * 16u;
                const float *prev_h = (r > 0u) ? (h_norm + (i * 16u + (r - 1u)) * 16u) : nullptr;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    float v = (b0[k] + d0v) * cur_h[k];
                    if (prev_h != nullptr) v += (b1[k] + d1v) * prev_h[k];
                    dst[k] = gl_rv::f32_to_bf16(v);
                }
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
            }
        }
    }
    FENCE();
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        const uint32_t kc = g >> 7;
        const uint32_t lt = g & 127u;
        const uint32_t first_t = kc * 128u;
        const uint32_t ct = (GL_DIM_STRIPS - first_t < 128u) ? (GL_DIM_STRIPS - first_t) : 128u;
        const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
        const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
        const uint32_t strip_l1 = GL_QKV_L1_ADDR + i * (NB * 256u);
        for (uint32_t nb = 0u; nb < NB; ++nb) {
            noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, strip_l1 + nb * 256u, 256u, wr_issued,
                          kc & 3u);
        }
    }
    noc1_wait_writes(wr_issued);
    sync_chip();
}

static void dflash_conv_finish_add_16(uint32_t base_dram, uint32_t m_rows) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t ch = c.dram_bank;
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    const auto *src = (const float *)GL_LOCAL_OUT_ADDR;
    auto *resid = (float *)kPf64ResidL1;
    const auto *dyn_fin = (const float *)kDf16DynFinL1;
    auto *base_tmp = (float *)(GL_QKV_L1_ADDR + 0x1000u);

    uint32_t b_rd = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, base_dram + (2u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u), 64u, 4u, 0u);
        noc0_read_raw(c.dram0_noc0, base_dram + (3u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u + 16u), 64u, 4u, 0u);
        b_rd += 2u;
    }
    if (n_dim > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - b_rd) < 0 || !noc_id_idle(kNoc0, 4u)) {}
        FENCE();
    }

    for (uint32_t i = 0u; i < n_dim; ++i) {
        const float *b0 = base_tmp + i * 32u;
        const float *b1 = b0 + 16u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float d0v = dyn_fin[(i * 2u + 0u) * 16u + r];
            const float d1v = (r > 0u) ? dyn_fin[(i * 2u + 1u) * 16u + r] : 0.0f;
            const float *cur_s = src + (i * 16u + r) * 16u;
            const float *prev_s = (r > 0u) ? (src + (i * 16u + (r - 1u)) * 16u) : nullptr;
            float *dst = resid + (i * 16u + r) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                float v = (b0[k] + d0v) * cur_s[k];
                if (prev_s != nullptr) v += (b1[k] + d1v) * prev_s[k];
                dst[k] += v;
            }
        }
    }
}

[[gnu::noinline]] static void dflash_run_attention_16(const volatile GlDflashLayerDesc &DL, uint32_t dl, uint32_t m_rows,
                                    uint32_t anchor_pos, uint32_t ctx_len) {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDflashDesc &df = dflash_ro();
    const auto *rcos_all = (const float *)kPf64RopeCosL1;
    const auto *rsin_all = (const float *)kPf64RopeSinL1;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    constexpr uint32_t NB = 2u;
    constexpr uint32_t out_stride = NB * 512u; // 1024 B

    constexpr uint32_t kRaw0L1   = GL_W_RING_ADDR + 0x00000u; //  8 KiB
    constexpr uint32_t kRaw1L1   = GL_W_RING_ADDR + 0x02000u; //  8 KiB
    constexpr uint32_t kQHeadL1  = GL_W_RING_ADDR + 0x04000u; //  8 KiB: [16, 128] FP32
    constexpr uint32_t kBlkKL1   = GL_W_RING_ADDR + 0x06000u; //  4 KiB: [16, 128] BF16
    constexpr uint32_t kBlkVL1   = GL_W_RING_ADDR + 0x07000u; //  4 KiB: [16, 128] BF16
    constexpr uint32_t kFaRecvL1 = GL_W_RING_ADDR + 0x10000u; // 24.8 KiB: 3 * 16 * 528

    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(GL_DFLASH_QKV_SPB, q0, q1);
    pf64_mvmul_kchunked(DL.qkv_dram, q0, q1, GL_DIM >> 4, DL.qkv_sb, DL.attn_fmt, NB);

    for (uint32_t i = 0u; i < (q1 - q0); ++i) {
        const uint32_t g = ch + 8u * (q0 + i);
        const uint32_t src_l1 = GL_LOCAL_OUT_ADDR + i * out_stride;
        if (g < 256u) {
            const uint32_t qh = g >> 3;
            noc0_write_nb(c.all_coords[qh], kRaw0L1 + (g & 7u) * out_stride, src_l1, out_stride);
        } else if (g < 320u) {
            const uint32_t hk = (g - 256u) >> 3;
            noc0_write_nb(c.all_coords[32u + hk], kRaw0L1 + (g & 7u) * out_stride, src_l1, out_stride);
        } else {
            const uint32_t hk = (g - 320u) >> 3;
            noc0_write_nb(c.all_coords[32u + hk], kRaw1L1 + (g & 7u) * out_stride, src_l1, out_stride);
        }
    }
    noc0_wait_writes();
    sync_chip();

    auto unpack_8 = [&](uint32_t raw_base, uint32_t r, float *dst128) {
        for (uint32_t s = 0u; s < 8u; ++s) {
            const auto *sp = (const float *)(raw_base + s * out_stride) + r * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dst128[s * 16u + k] = sp[k];
        }
    };

    if (rank < GL_Q_HEADS) {
        auto *qn_w = (float *)GL_QKV_L1_ADDR;
        noc0_read_sync(c.dram0_noc0, DL.q_norm_dram, uint32_t(qn_w), GL_HEAD_DIM * 4u);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            float *qdst = (float *)kQHeadL1 + r * GL_HEAD_DIM;
            unpack_8(kRaw0L1, r, qdst);
            qk_norm_and_rope_128_w(qdst, qn_w, 0u, rcos_all + r * 64u, rsin_all + r * 64u);
        }
        FENCE();
        const uint32_t q_bytes = m_rows * GL_HEAD_DIM * 4u;
        noc0_write_nb(c.all_coords[rank + 32u], kQHeadL1, kQHeadL1, q_bytes);
        noc0_write_nb(c.all_coords[rank + 64u], kQHeadL1, kQHeadL1, q_bytes);
        noc0_wait_writes();
    } else if (rank < GL_Q_HEADS + GL_DFLASH_KV_HEADS) {
        const uint32_t hk = rank - GL_Q_HEADS;
        auto *kn_w = (float *)GL_QKV_L1_ADDR;
        noc0_read_sync(c.dram0_noc0, DL.k_norm_dram, uint32_t(kn_w), GL_HEAD_DIM * 4u);
        auto *tmp_k = (float *)(GL_QKV_L1_ADDR + 512u);
        auto *tmp_v = (float *)(GL_QKV_L1_ADDR + 1024u);
        auto *bk = (uint16_t *)kBlkKL1;
        auto *bv = (uint16_t *)kBlkVL1;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            unpack_8(kRaw0L1, r, tmp_k);
            qk_norm_and_rope_128_w(tmp_k, kn_w, 0u, rcos_all + r * 64u, rsin_all + r * 64u);
            unpack_8(kRaw1L1, r, tmp_v);
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                bk[r * GL_HEAD_DIM + d] = gl_rv::f32_to_bf16(tmp_k[d]);
                bv[r * GL_HEAD_DIM + d] = gl_rv::f32_to_bf16(tmp_v[d]);
            }
        }
        FENCE();
        const uint32_t blk_bytes = m_rows * 256u;
        for (uint32_t gq = 0u; gq < 4u; ++gq) {
            const uint32_t qh = hk * 4u + gq;
            noc0_write_nb(c.all_coords[qh], kBlkKL1, kBlkKL1, blk_bytes);
            noc0_write_nb(c.all_coords[qh], kBlkVL1, kBlkVL1, blk_bytes);
        }
        noc0_wait_writes();
    }
    sync_chip();

    if (rank < 96u) {
        const uint32_t qh = rank & 31u;
        const uint32_t part = rank >> 5;
        const uint32_t hk = qh >> 2;
        const uint32_t ctx_start = (ctx_len > GL_DFLASH_RING_SIZE) ? (ctx_len - GL_DFLASH_RING_SIZE) : 0u;
        const uint32_t n_ctx = ctx_len - ctx_start;
        const uint32_t tok_s = ctx_start + (n_ctx * part) / 3u;
        const uint32_t tok_e = ctx_start + (n_ctx * (part + 1u)) / 3u;

        auto *sts = (FaPartial *)GL_QKV_L1_ADDR;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            sts[r].m = -1e30f;
            sts[r].l = 0.0f;
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) sts[r].o[d] = 0.0f;
        }
        const float *qbase = (const float *)kQHeadL1;
        const auto *k_u32 = (const uint32_t *)GL_KV_SCRATCH_ADDR;
        const auto *v_u32 = (const uint32_t *)(GL_KV_SCRATCH_ADDR + 16384u);
        const uint32_t ring_base = df.kv_ring_base + dl * GL_DFLASH_LAYER_KV_BYTES;
        const uint32_t src_noc0 = c.dram_ch_noc0[hk];

        constexpr uint32_t kQTiled0 = GL_LOCAL_OUT_ADDR + 0xC000u; // 2 KiB: rows 0..7
        constexpr uint32_t kQTiled1 = GL_LOCAL_OUT_ADDR + 0xC800u; // 2 KiB: rows 8..m_rows-1
        const uint32_t m1 = m_rows - 8u;
        fa_pack_q_tiled_bf16(qbase, 8u, kQTiled0);
        fa_pack_q_tiled_bf16(qbase + 8u * GL_HEAD_DIM, m1, kQTiled1);

        uint32_t r_win_lo[16]{}, r_win_hi[16]{};
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const uint32_t q_pos = anchor_pos + r;
            r_win_lo[r] = (q_pos >= GL_DFLASH_RING_SIZE) ? (q_pos - GL_DFLASH_RING_SIZE + 1u) : 0u;
            r_win_hi[r] = ctx_len;
        }

        uint32_t cur = tok_s;
        while (cur < tok_e) {
            const uint32_t slot0 = cur & (GL_DFLASH_RING_SIZE - 1u);
            const uint32_t until_wrap = GL_DFLASH_RING_SIZE - slot0;
            uint32_t nt = tok_e - cur;
            if (nt > 64u) nt = 64u;
            if (nt > until_wrap) nt = until_wrap;

            noc0_read_kv_pair(src_noc0, ring_base + slot0 * 256u, ring_base + 524288u + slot0 * 256u,
                              GL_KV_SCRATCH_ADDR, GL_KV_SCRATCH_ADDR + 16384u, nt * 256u);

            if (nt >= 8u) {
                fa_scan_block_fpu(kQTiled0, k_u32, v_u32, nt, cur, 8u, kDflashAttnScale, r_win_lo, r_win_hi, sts);
                fa_scan_block_fpu(kQTiled1, k_u32, v_u32, nt, cur, m1, kDflashAttnScale, r_win_lo + 8u, r_win_hi + 8u,
                                  sts + 8u);
            } else {
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    const uint32_t lo = (cur > r_win_lo[r]) ? cur : r_win_lo[r];
                    const uint32_t hi = cur + nt;
                    if (lo < hi) {
                        const uint32_t off = lo - cur;
                        fa_scan_block_1q_scale(qbase + r * GL_HEAD_DIM, k_u32 + off * 64u, v_u32 + off * 64u,
                                               hi - lo, kDflashAttnScale, sts[r]);
                    }
                }
            }
            cur += nt;
        }

        if (part == 0u) {
            const auto *bk_u32 = (const uint32_t *)kBlkKL1;
            const auto *bv_u32 = (const uint32_t *)kBlkVL1;
            uint32_t b_lo[8], b_hi[8];
            for (uint32_t r = 0u; r < 8u; ++r) { b_lo[r] = 0u; b_hi[r] = m_rows; }
            fa_scan_block_fpu(kQTiled0, bk_u32, bv_u32, m_rows, 0u, 8u, kDflashAttnScale, b_lo, b_hi, sts);
            fa_scan_block_fpu(kQTiled1, bk_u32, bv_u32, m_rows, 0u, m1, kDflashAttnScale, b_lo, b_hi, sts + 8u);
        }
        FENCE();
        noc0_write_sync(c.all_coords[qh], kFaRecvL1 + part * (16u * sizeof(FaPartial)),
                        GL_QKV_L1_ADDR, m_rows * sizeof(FaPartial));
    }
    sync_chip();

    if (rank < GL_Q_HEADS) {
        auto *tbuf = (uint16_t *)GL_QKV_L1_ADDR; // [8][NB=2][8][16] BF16 = 4 KiB
        auto *o_rows = (float *)GL_LOCAL_OUT_ADDR;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            float m_tot = -1e30f, l_tot = 0.0f;
            float *o_tot = o_rows + r * GL_HEAD_DIM;
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = 0.0f;
            for (uint32_t p = 0u; p < 3u; ++p) {
                const auto *fp = (const FaPartial *)(kFaRecvL1 + (p * 16u + r) * sizeof(FaPartial));
                if (fp->l == 0.0f) continue;
                if (fp->m > m_tot) {
                    const float alpha = gl_rv::fast_expf(m_tot - fp->m);
                    l_tot = l_tot * alpha + fp->l;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] = o_tot[d] * alpha + fp->o[d];
                    m_tot = fp->m;
                } else {
                    const float beta = gl_rv::fast_expf(fp->m - m_tot);
                    l_tot += fp->l * beta;
                    for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] += fp->o[d] * beta;
                }
            }
            const float inv_l = (l_tot > 0.0f) ? gl_rv::fast_rcp(l_tot) : 0.0f;
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) o_tot[d] *= inv_l;
        }
        for (uint32_t t = 0u; t < 8u; ++t) {
            for (uint32_t r = 0u; r < 16u; ++r) {
                uint16_t *dst = tbuf + (t * 16u + r) * 16u;
                if (r < m_rows) {
                    const float *op = o_rows + r * GL_HEAD_DIM + t * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(op[k]);
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                }
            }
        }
        FENCE();
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t g = rank * 8u + t;
            const uint32_t kc = g >> 7;
            const uint32_t lt = g & 127u;
            const uint32_t first_t = kc * 128u;
            const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
            const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
            const uint32_t strip_l1 = GL_QKV_L1_ADDR + t * (NB * 256u);
            for (uint32_t nb = 0u; nb < NB; ++nb) {
                noc1_write_nb(dst_noc1, chunk_dram + (nb * 128u + lt) * 256u, strip_l1 + nb * 256u, 256u, wr_issued,
                              kc & 3u);
            }
        }
        noc1_wait_writes(wr_issued);
    }
    sync_chip();
}

[[gnu::noinline]] static void run_dflash_step_16() {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDecCmd &cmd = cmd_rw();
    const volatile GlDflashDesc &df = dflash_ro();
    const uint32_t m_rows = cmd.m_rows; // 9..16 (normally 16 = 1 anchor + 15 masks)
    constexpr uint32_t NB = 2u;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t anchor_pos = cmd.pos[0];
    const uint32_t ctx_len = cmd.seq_len[0];

    g_x_ready_ep = 0u;
    g_rect_done_ep = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) {
        *(volatile uint32_t *)(kPf64XReadyL1 + b * 16u) = 0u;
    }
    for (uint32_t i = 0u; i < 120u; ++i) {
        ((volatile uint32_t *)(kRectDoneL1 + i * 16u))[0] = 0u;
    }
    FENCE();

    // 1. Core 0 reads & mcasts FP32 RoPE cos/sin[0..m_rows-1][64] from GL_DSCR_PF_ROPE
    if (rank == 0u) {
        const uint32_t rope_bytes = m_rows * 64u * 4u;
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_ROPE, kPf64RopeCosL1, rope_bytes);
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, kPf64RopeSinL1,
                       rope_bytes);
        noc0_mcast_all(kPf64RopeCosL1, kPf64RopeCosL1, rope_bytes, false);
        noc0_mcast_all(kPf64RopeSinL1, kPf64RopeSinL1, rope_bytes, false);
    }
    sync_chip();

    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    // 2. Load noise_embedding[0..m_rows-1] from GL_DSCR_PF_X_IN -> kPf64ResidL1
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            noc0_read_sync(c.dram0_noc0,
                           c.scratch_dram_addr + GL_DSCR_PF_X_IN + (r * GL_DIM + g * 16u) * 4u,
                           kPf64ResidL1 + (i * 16u + r) * 64u, 64u);
        }
    }
    sync_chip();

    uint32_t p0 = 0u, p1 = 0u;
    my_bank_range(GL_INTER_SPB, p0, p1);
    const uint32_t n_pairs = p1 - p0;

    // 3. Run 5 DFlash-2 layers at NB = 2 (1x GDDR6 weight stream across all 16 tokens!)
    for (uint32_t dl = 0u; dl < df.num_layers; ++dl) {
        const volatile GlDflashLayerDesc &DL = df.layers[dl];

        pf64_rmsnorm((const float *)kPf64ResidL1, DL.norm_in_dram, 1e-5f, m_rows, NB, false, true);
        dflash_compute_hnorm_16(m_rows, n_dim);
        dflash_conv_prepare_16(DL.attn_conv_proj_dram, DL.attn_conv_base_dram, DL.conv_sb, DL.attn_fmt, m_rows);
        dflash_run_attention_16(DL, dl, m_rows, anchor_pos, ctx_len);
        pf64_mvmul_kchunked(DL.o_proj_dram, d0, d1, GL_Q_DIM >> 4, DL.o_sb, DL.attn_fmt, NB);
        dflash_conv_finish_add_16(DL.attn_conv_base_dram, m_rows);
        sync_chip();

        pf64_rmsnorm((const float *)kPf64ResidL1, DL.norm_post_attn_dram, 1e-5f, m_rows, NB, false, true);
        dflash_compute_hnorm_16(m_rows, n_dim);
        dflash_conv_prepare_16(DL.mlp_conv_proj_dram, DL.mlp_conv_base_dram, DL.conv_sb, DL.attn_fmt, m_rows);

        pf64_mvmul_kchunked(DL.mlp_gu_dram, p0 * 2u, p1 * 2u, GL_DIM >> 4, DL.gu_sb, DL.mlp_fmt, NB);
        constexpr uint32_t gu_strip_bytes = NB * 512u;
        constexpr uint32_t out_pair_bytes = NB * 256u;
        run_local_vec(GL_VEC_SWIGLU_BF16, n_pairs, NB * 8u, GL_LOCAL_OUT_ADDR, GL_LOCAL_OUT_ADDR + gu_strip_bytes,
                      GL_QKV_L1_ADDR, 2u * gu_strip_bytes, 2u * gu_strip_bytes, out_pair_bytes);
        if (m_rows < 16u) {
            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                auto *z = (uint32_t *)(GL_QKV_L1_ADDR + pi * out_pair_bytes + m_rows * 32u);
                const uint32_t nw = (16u - m_rows) * 8u;
                for (uint32_t k = 0u; k < nw; ++k) z[k] = 0u;
            }
        }
        FENCE();
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
            const uint32_t g = ch + 8u * (p0 + pi);
            const uint32_t kc = g >> 7;
            const uint32_t lt = g & 127u;
            const uint32_t first_t = kc * 128u;
            const uint32_t ct = (GL_INTER_STRIPS - first_t < 128u) ? (GL_INTER_STRIPS - first_t) : 128u;
            const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
            const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
            const uint32_t pair_l1 = GL_QKV_L1_ADDR + pi * out_pair_bytes;
            for (uint32_t nb = 0u; nb < NB; ++nb) {
                noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, pair_l1 + nb * 256u, 256u, wr_issued,
                              kc & 3u);
            }
        }
        noc1_wait_writes(wr_issued);
        sync_chip();

        pf64_mvmul_kchunked(DL.mlp_down_dram, d0, d1, GL_INTER >> 4, DL.down_sb, DL.mlp_fmt, NB);
        dflash_conv_finish_add_16(DL.mlp_conv_base_dram, m_rows);
        sync_chip();
    }

    // 4. Final drafter norm -> save FP32 h_out[0..m_rows-1] to GL_DSCR_PF_X_IN + GL_DSCR_PF_ACT for shared lm_head
    pf64_rmsnorm((const float *)kPf64ResidL1, df.norm_dram, 1e-5f, m_rows, NB, false, true);
    dflash_compute_hnorm_16(m_rows, n_dim);
    FENCE();
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            noc1_write_nb(c.dram0_noc1,
                          c.scratch_dram_addr + GL_DSCR_PF_X_IN + (r * GL_DIM + g * 16u) * 4u,
                          kDf16HNormL1 + (i * 16u + r) * 64u, 64u, wr_issued, 0u);
        }
    }
    noc1_wait_writes(wr_issued);
    sync_chip();

    // 5. Shared Target LM Head + Parallel On-Device Top-16 Reduction across Cores 0..n_drafts-1!
    if ((cmd.flags & 2u) != 0u) {
        const uint32_t n_drafts = m_rows - 1u; // <= 15
        auto *t16_ord  = (int32_t *)(GL_QKV_L1_ADDR + 0x0000u);  // 15 * 16 * 4 = 960 B
        auto *t16_id   = (uint32_t *)(GL_QKV_L1_ADDR + 0x0400u); // 960 B
        auto *t16_bits = (uint32_t *)(GL_QKV_L1_ADDR + 0x0800u); // 960 B
        int32_t min_ord[15];
        uint32_t min_idx[15];
        for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
            min_ord[dr] = -0x7FFFFFFF;
            min_idx[dr] = 0u;
            for (uint32_t j = 0u; j < GL_DFLASH_TOP_K; ++j) {
                t16_ord[dr * GL_DFLASH_TOP_K + j] = -0x7FFFFFFF;
                t16_id[dr * GL_DFLASH_TOP_K + j] = 0u;
                t16_bits[dr * GL_DFLASH_TOP_K + j] = 0xFF7FFFFFu;
            }
        }

        uint32_t v0 = 0u, v1 = 0u;
        my_bank_range(GL_VOCAB_SPB, v0, v1);
        constexpr uint32_t kMaxLmhChunk = 48u; // 48 * 1024 = 48 KiB <= 112 KiB
        const uint32_t n_v = v1 - v0;
        constexpr uint32_t lmh_strip_stride = NB * 512u;
        for (uint32_t off = 0u; off < n_v; off += kMaxLmhChunk) {
            const uint32_t cnt = (n_v - off < kMaxLmhChunk) ? (n_v - off) : kMaxLmhChunk;
            pf64_mvmul_kchunked(c.lmhead_dram, v0 + off, v0 + off + cnt, GL_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, NB);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t g = ch + 8u * (v0 + off + i);
                const uint32_t tok_base = g * 16u;
                const uint32_t strip_l1 = GL_LOCAL_OUT_ADDR + i * lmh_strip_stride;
                for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
                    const uint32_t r = dr + 1u;
                    const auto *ru = (const uint32_t *)(strip_l1 + r * 64u);
                    int32_t cur_min = min_ord[dr];
                    uint32_t cur_min_i = min_idx[dr];
                    int32_t *ro = t16_ord + dr * GL_DFLASH_TOP_K;
                    uint32_t *ri = t16_id + dr * GL_DFLASH_TOP_K;
                    uint32_t *rb = t16_bits + dr * GL_DFLASH_TOP_K;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t tid = tok_base + k;
                        if (tid < GL_VOCAB_SIZE) {
                            const uint32_t u = ru[k];
                            const int32_t o = f32_ord_bits(u);
                            if (o > cur_min) {
                                ro[cur_min_i] = o;
                                ri[cur_min_i] = tid;
                                rb[cur_min_i] = u;
                                int32_t nm = ro[0];
                                uint32_t ni = 0u;
                                for (uint32_t j = 1u; j < GL_DFLASH_TOP_K; ++j) {
                                    if (ro[j] < nm) { nm = ro[j]; ni = j; }
                                }
                                cur_min = nm;
                                cur_min_i = ni;
                            }
                        }
                    }
                    min_ord[dr] = cur_min;
                    min_idx[dr] = cur_min_i;
                }
            }
        }
        sync_chip();

        // Softcap only the 16 local winners per draft row, scatter 128 B/core to cores 0..n_drafts-1
        auto *t16_out = (GlTop16Entry *)(GL_QKV_L1_ADDR + 0x1000u); // 15 * 128 = 1,920 B
        for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
            for (uint32_t j = 0u; j < GL_DFLASH_TOP_K; ++j) {
                const uint32_t idx = dr * GL_DFLASH_TOP_K + j;
                t16_out[idx].id = t16_id[idx];
                const float raw_v = gl_rv::bits_f32(t16_bits[idx]);
                t16_out[idx].val = (t16_ord[idx] > -0x7FFFFFFF)
                                       ? (kLogitSoftcap * gl_rv::fast_tanh(raw_v * kLogitPreScale))
                                       : -1e30f;
            }
        }
        FENCE();
        for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
            noc0_write_nb(c.all_coords[dr], GL_W_RING_ADDR + rank * 128u, GL_QKV_L1_ADDR + 0x1000u + dr * 128u, 128u);
        }
        noc0_wait_writes();
        sync_chip();

        if (rank < n_drafts) {
            const uint32_t n_cand = c.num_cores * GL_DFLASH_TOP_K; // 1,920
            auto *cands = (GlTop16Entry *)GL_W_RING_ADDR;
            auto *gtop = (GlTop16Entry *)(GL_QKV_L1_ADDR + 0x4000u); // 128 B (64B-aligned!)
            for (uint32_t k = 0u; k < GL_DFLASH_TOP_K; ++k) {
                uint32_t best_j = 0u;
                float best_v = -1e30f;
                for (uint32_t j = 0u; j < n_cand; ++j) {
                    if (cands[j].val > best_v) {
                        best_v = cands[j].val;
                        best_j = j;
                    }
                }
                gtop[k] = cands[best_j];
                cands[best_j].val = -1e30f;
            }
            FENCE();
            noc1_write_sync(c.dram0_noc1, c.scratch_dram_addr + GL_DSCR_TOP_OUT + rank * 128u,
                            GL_QKV_L1_ADDR + 0x4000u, 128u, 0u);
        }
        sync_chip();
    }
}

// ---- Batched Multi-User DFlash-2 (B=1..8 users, m_rows = B*K <= 32, NB <= 4) ----
// Each user slot s in [0..B-1] has its own isolated 512-token KV ring in df.kv_ring_batch_base (10 MiB/bank),
// isolated conv1d boundary (r == slot_r0[s]), and isolated [ctx_ring[s], block[s]] GQA-4 attention on 8*B <= 64 cores!
[[gnu::noinline]] static void run_dflash_append_ctx_batch() {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDecCmd &cmd = cmd_rw();
    const volatile GlDflashDesc &df = dflash_ro();
    const uint32_t m_rows = cmd.m_rows; // 1..32
    const uint32_t NB = (m_rows + 7u) >> 3;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const bool from_pf64 = (cmd.flags & 1u) != 0u;

    g_x_ready_ep = 0u;
    g_rect_done_ep = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) {
        *(volatile uint32_t *)(kPf64XReadyL1 + b * 16u) = 0u;
    }
    for (uint32_t i = 0u; i < 120u; ++i) {
        ((volatile uint32_t *)(kRectDoneL1 + i * 16u))[0] = 0u;
    }
    FENCE();

    if (rank == 0u) {
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_B32_META, kB32MetaL1, sizeof(GlBatch32Meta));
        const uint32_t rope_bytes = m_rows * 64u * 4u;
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_ROPE, kPf64RopeCosL1, rope_bytes);
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, kPf64RopeSinL1,
                       rope_bytes);
        noc0_mcast_all(kB32MetaL1, kB32MetaL1, sizeof(GlBatch32Meta), false);
        noc0_mcast_all(kPf64RopeCosL1, kPf64RopeCosL1, rope_bytes, false);
        noc0_mcast_all(kPf64RopeSinL1, kPf64RopeSinL1, rope_bytes, false);
    }
    sync_chip();

    const auto *meta = (const GlBatch32Meta *)kB32MetaL1;
    const auto *rcos_all = (const float *)kPf64RopeCosL1;
    const auto *rsin_all = (const float *)kPf64RopeSinL1;
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    // 1. Project 5 concatenated target taps via fc.0..fc.4 -> accumulate FP32 into kPf64ResidL1
    const uint32_t tap_region = from_pf64 ? GL_DSCR_PF_TAPS : GL_DSCR_TAPS;
    const uint32_t tap_stride = from_pf64 ? GL_DSCR_PF_TAP_STRIDE : GL_DSCR_TAP_STRIDE;
    const uint32_t strip_bf16_bytes = NB * 256u;
    for (uint32_t t = 0u; t < 5u; ++t) {
        const uint32_t tap_base = c.scratch_dram_addr + tap_region + t * tap_stride;
        auto *tile_buf = (uint16_t *)GL_QKV_L1_ADDR;
        auto *f32_tmp = (float *)(GL_QKV_L1_ADDR + 0x2000u);
        for (uint32_t i = 0u; i < n_dim; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            uint16_t *strip_dst = tile_buf + i * (NB * 128u);
            for (uint32_t r = 0u; r < NB * 8u; ++r) {
                uint16_t *dst = strip_dst + r * 16u;
                if (r < m_rows) {
                    const uint32_t src_r = meta->top1_token[r];
                    noc0_read_sync(c.dram0_noc0, tap_base + (src_r * GL_DIM + g * 16u) * 4u, uint32_t(f32_tmp), 64u);
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(f32_tmp[k]);
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                }
            }
        }
        FENCE();
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t i = 0u; i < n_dim; ++i) {
            const uint32_t g = ch + 8u * (d0 + i);
            const uint32_t kc = g >> 7;
            const uint32_t lt = g & 127u;
            const uint32_t first_t = kc * 128u;
            const uint32_t ct = (GL_DIM_STRIPS - first_t < 128u) ? (GL_DIM_STRIPS - first_t) : 128u;
            const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
            const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
            const uint32_t strip_l1 = GL_QKV_L1_ADDR + i * strip_bf16_bytes;
            for (uint32_t nb = 0u; nb < NB; ++nb) {
                noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, strip_l1 + nb * 256u, 256u, wr_issued,
                              kc & 3u);
            }
        }
        noc1_wait_writes(wr_issued);
        sync_chip();

        pf64_mvmul_kchunked(df.fc_dram[t], d0, d1, GL_DIM >> 4, df.fc_sb, df.fc_fmt, NB);
        auto *resid = (float *)kPf64ResidL1;
        const auto *out = (const float *)GL_LOCAL_OUT_ADDR;
        const uint32_t n_floats = n_dim * NB * 8u * 16u;
        if (t == 0u) {
            for (uint32_t k = 0u; k < n_floats; ++k) resid[k] = out[k];
        } else {
            for (uint32_t k = 0u; k < n_floats; ++k) resid[k] += out[k];
        }
        sync_chip();
    }

    // 2. hidden_norm -> 8-bank GL_DSCR_PF_ACT
    pf64_rmsnorm((const float *)kPf64ResidL1, df.hidden_norm_dram, 1e-5f, m_rows, NB, false, true);

    // 3. For each drafter layer 0..4: kv_proj -> K-norm + RoPE -> write per-slot 512-tok ring!
    constexpr uint32_t kRaw0L1 = GL_W_RING_ADDR + 0x00000u; // <= 32 KiB (8 strips * <=64 * 64B)
    constexpr uint32_t kRaw1L1 = GL_W_RING_ADDR + 0x08000u; // <= 32 KiB
    const uint32_t out_stride = NB * 512u;
    uint32_t k0 = 0u, k1 = 0u;
    my_bank_range(16u, k0, k1);

    for (uint32_t dl = 0u; dl < df.num_layers; ++dl) {
        const volatile GlDflashLayerDesc &DL = df.layers[dl];
        pf64_mvmul_kchunked(DL.qkv_dram, 32u + k0, 32u + k1, GL_DIM >> 4, DL.qkv_sb, DL.attn_fmt, NB);

        for (uint32_t i = 0u; i < (k1 - k0); ++i) {
            const uint32_t g_rel = ch + 8u * (k0 + i);
            const uint32_t src_l1 = GL_LOCAL_OUT_ADDR + i * out_stride;
            if (g_rel < 64u) {
                const uint32_t hk = g_rel >> 3;
                noc0_write_nb(c.all_coords[hk], kRaw0L1 + (g_rel & 7u) * out_stride, src_l1, out_stride);
            } else {
                const uint32_t hk = (g_rel - 64u) >> 3;
                noc0_write_nb(c.all_coords[hk], kRaw1L1 + (g_rel & 7u) * out_stride, src_l1, out_stride);
            }
        }
        noc0_wait_writes();
        sync_chip();

        if (rank < GL_DFLASH_KV_HEADS) {
            const uint32_t hk = rank;
            auto *kn_w = (float *)(GL_QKV_L1_ADDR + 0x2000u);
            noc0_read_sync(c.dram0_noc0, DL.k_norm_dram, uint32_t(kn_w), GL_HEAD_DIM * 4u);
            auto *tmp_k = (float *)GL_QKV_L1_ADDR;
            auto *tmp_v = (float *)(GL_QKV_L1_ADDR + 512u);
            auto *kv_bf16 = (uint16_t *)GL_KV_SCRATCH_ADDR;
            const uint32_t layer_ring_base = df.kv_ring_batch_base + dl * GL_DFLASH_BATCH_LAYER_KV_BYTES;
            const uint32_t dst_noc1 = c.dram_ch_noc1[hk];

            for (uint32_t r = 0u; r < m_rows; ++r) {
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const auto *sk = (const float *)(kRaw0L1 + s * out_stride) + r * 16u;
                    const auto *sv = (const float *)(kRaw1L1 + s * out_stride) + r * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        tmp_k[s * 16u + k] = sk[k];
                        tmp_v[s * 16u + k] = sv[k];
                    }
                }
                qk_norm_and_rope_128_w(tmp_k, kn_w, 0u, rcos_all + r * 64u, rsin_all + r * 64u);
                for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                    kv_bf16[d] = gl_rv::f32_to_bf16(tmp_k[d]);
                    kv_bf16[128u + d] = gl_rv::f32_to_bf16(tmp_v[d]);
                }
                FENCE();
                const uint32_t slot = meta->slot_id[r];
                const uint32_t slot_base = layer_ring_base + slot * GL_DFLASH_BATCH_SLOT_KV_BYTES;
                const uint32_t slot_p = meta->pos[r] & (GL_DFLASH_BATCH_RING_SIZE - 1u);
                noc1_write_sync(dst_noc1, slot_base + slot_p * 256u, GL_KV_SCRATCH_ADDR, 256u, hk);
                noc1_write_sync(dst_noc1, slot_base + 131072u + slot_p * 256u, GL_KV_SCRATCH_ADDR + 256u, 256u, hk);
            }
        }
        sync_chip();
    }
}

static void dflash_compute_hnorm_nb(uint32_t m_rows, uint32_t NB, uint32_t n_dim) {
    const uint32_t row_stride = NB * 8u;
    const auto *resid = (const float *)kPf64ResidL1;
    const auto *ir = (const float *)kPf64InvRmsL1;
    const auto *nw = (const float *)GL_NORM_SHARD_ADDR;
    auto *h_norm = (float *)kDf16HNormL1;
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const float *wp = nw + i * 16u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float inv = ir[r];
            const float *src = resid + (i * row_stride + r) * 16u;
            float *dst = h_norm + (i * row_stride + r) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k] * inv * wp[k];
        }
    }
}

static void dflash_conv_prepare_batch(uint32_t proj_dram, uint32_t base_dram, uint32_t proj_sb, uint32_t proj_fmt,
                                      uint32_t m_rows, uint32_t NB, const GlBatch32Meta *meta) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t ch = c.dram_bank;
    const uint32_t row_stride = NB * 8u;
    const uint32_t out_stride = NB * 512u;
    constexpr uint32_t kDynBufL1 = GL_W_RING_ADDR + 0x00000u; // 104 * <=4096 = <=416 KiB (<= 0x68000 < 0x80000!)

    uint32_t p0 = 0u, p1 = 0u;
    my_bank_range(GL_DFLASH_CONV_SPB, p0, p1);
    pf64_mvmul_kchunked(proj_dram, p0, p1, GL_DIM >> 4, proj_sb, proj_fmt, NB);

    for (uint32_t i = 0u; i < (p1 - p0); ++i) {
        const uint32_t g = ch + 8u * (p0 + i);
        noc0_write_nb(c.lead_noc0, kDynBufL1 + g * out_stride, GL_LOCAL_OUT_ADDR + i * out_stride, out_stride);
    }
    noc0_wait_writes();
    sync_chip();
    if (c.core_rank == 0u) {
        noc0_mcast_all(kDynBufL1, kDynBufL1, 104u * out_stride, false);
    }
    sync_chip();

    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;
    const auto *h_norm = (const float *)kDf16HNormL1;
    auto *dyn_fin = (float *)kDf16DynFinL1;
    auto *base_tmp = (float *)(GL_QKV_L1_ADDR + 0x2000u);
    auto *tile_buf = (uint16_t *)GL_QKV_L1_ADDR; // <= 4 KiB ([n_dim<=4][NB<=4][8][16] BF16)

    auto read_dyn = [&](uint32_t phase, uint32_t off, uint32_t g, uint32_t r) -> float {
        const uint32_t idx = ((phase * 2u + off) * GL_DIM_STRIPS) + g;
        const uint32_t s = idx >> 4;
        const uint32_t lane = idx & 15u;
        return ((const float *)(kDynBufL1 + s * out_stride))[r * 16u + lane];
    };

    uint32_t b_rd = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, base_dram + (0u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u), 64u, 4u, 0u);
        noc0_read_raw(c.dram0_noc0, base_dram + (1u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u + 16u), 64u, 4u, 0u);
        b_rd += 2u;
    }
    if (n_dim > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - b_rd) < 0 || !noc_id_idle(kNoc0, 4u)) {}
        FENCE();
    }

    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        const float *b0 = base_tmp + i * 32u;
        const float *b1 = b0 + 16u;

        for (uint32_t r = 0u; r < m_rows; ++r) {
            dyn_fin[(i * 2u + 0u) * 64u + r] = read_dyn(1u, 0u, g, r);
            dyn_fin[(i * 2u + 1u) * 64u + r] = read_dyn(1u, 1u, g, r);
        }

        uint16_t *strip_dst = tile_buf + i * (NB * 128u);
        for (uint32_t r = 0u; r < row_stride; ++r) {
            uint16_t *dst = strip_dst + r * 16u;
            if (r < m_rows) {
                const bool has_prev = (r > meta->slot_r0[meta->slot_id[r]]);
                const float d0v = read_dyn(0u, 0u, g, r);
                const float d1v = has_prev ? read_dyn(0u, 1u, g, r) : 0.0f;
                const float *cur_h = h_norm + (i * row_stride + r) * 16u;
                const float *prev_h = has_prev ? (h_norm + (i * row_stride + (r - 1u)) * 16u) : nullptr;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    float v = (b0[k] + d0v) * cur_h[k];
                    if (prev_h != nullptr) v += (b1[k] + d1v) * prev_h[k];
                    dst[k] = gl_rv::f32_to_bf16(v);
                }
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
            }
        }
    }
    FENCE();
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        const uint32_t kc = g >> 7;
        const uint32_t lt = g & 127u;
        const uint32_t first_t = kc * 128u;
        const uint32_t ct = (GL_DIM_STRIPS - first_t < 128u) ? (GL_DIM_STRIPS - first_t) : 128u;
        const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
        const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
        const uint32_t strip_l1 = GL_QKV_L1_ADDR + i * (NB * 256u);
        for (uint32_t nb = 0u; nb < NB; ++nb) {
            noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, strip_l1 + nb * 256u, 256u, wr_issued,
                          kc & 3u);
        }
    }
    noc1_wait_writes(wr_issued);
    sync_chip();
}

static void dflash_conv_finish_add_batch(uint32_t base_dram, uint32_t m_rows, uint32_t NB, const GlBatch32Meta *meta) {
    const volatile GlDecCfg &c = cfg_ro();
    const uint32_t ch = c.dram_bank;
    const uint32_t row_stride = NB * 8u;
    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    const auto *src = (const float *)GL_LOCAL_OUT_ADDR;
    auto *resid = (float *)kPf64ResidL1;
    const auto *dyn_fin = (const float *)kDf16DynFinL1;
    auto *base_tmp = (float *)(GL_QKV_L1_ADDR + 0x2000u);

    uint32_t b_rd = PHYS_RD32(kNoc0RdResp);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_raw(c.dram0_noc0, base_dram + (2u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u), 64u, 4u, 0u);
        noc0_read_raw(c.dram0_noc0, base_dram + (3u * GL_DIM + g * 16u) * 4u, uint32_t(base_tmp + i * 32u + 16u), 64u, 4u, 0u);
        b_rd += 2u;
    }
    if (n_dim > 0u) {
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - b_rd) < 0 || !noc_id_idle(kNoc0, 4u)) {}
        FENCE();
    }

    for (uint32_t i = 0u; i < n_dim; ++i) {
        const float *b0 = base_tmp + i * 32u;
        const float *b1 = b0 + 16u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const bool has_prev = (r > meta->slot_r0[meta->slot_id[r]]);
            const float d0v = dyn_fin[(i * 2u + 0u) * 64u + r];
            const float d1v = has_prev ? dyn_fin[(i * 2u + 1u) * 64u + r] : 0.0f;
            const float *cur_s = src + (i * row_stride + r) * 16u;
            const float *prev_s = has_prev ? (src + (i * row_stride + (r - 1u)) * 16u) : nullptr;
            float *dst = resid + (i * row_stride + r) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                float v = (b0[k] + d0v) * cur_s[k];
                if (prev_s != nullptr) v += (b1[k] + d1v) * prev_s[k];
                dst[k] += v;
            }
        }
    }
}

// Zero-Merge GQA-4 Batched DFlash-2 Attention: 8*B (<= 64) cores, 1 core per (slot s, kv_head hk)!
// Each core owns 4 Q heads + 1 KV head for user s -> ZERO Q/KV broadcast, ZERO merge, 1x KV ring read!
[[gnu::noinline]] static void dflash_run_attention_batch(const volatile GlDflashLayerDesc &DL, uint32_t dl, uint32_t m_rows, uint32_t NB,
                                       const GlBatch32Meta *meta) {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDflashDesc &df = dflash_ro();
    const auto *rcos_all = (const float *)kPf64RopeCosL1;
    const auto *rsin_all = (const float *)kPf64RopeSinL1;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t out_stride = NB * 512u;
    const uint32_t num_slots = meta->num_slots;

    constexpr uint32_t kRawQL1  = GL_W_RING_ADDR + 0x00000u; // 16 KiB: [g_slot][q_loc][sub][128] FP32
    constexpr uint32_t kRawKL1  = GL_W_RING_ADDR + 0x04000u; //  8 KiB: [g_slot][sub][128] FP32
    constexpr uint32_t kRawVL1  = GL_W_RING_ADDR + 0x06000u; //  8 KiB: [g_slot][sub][128] FP32
    constexpr uint32_t kBlkKL1  = GL_W_RING_ADDR + 0x08000u; //  4 KiB: [sub<=16][128] BF16
    constexpr uint32_t kBlkVL1  = GL_W_RING_ADDR + 0x09000u; //  4 KiB: [sub<=16][128] BF16

    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(GL_DFLASH_QKV_SPB, q0, q1);
    pf64_mvmul_kchunked(DL.qkv_dram, q0, q1, GL_DIM >> 4, DL.qkv_sb, DL.attn_fmt, NB);

    // Adaptive Q-head split: B<=3 -> 1 Q/core, B=4..7 -> 2 Q/core, B=8..16 -> 4 Q/core (wraps >120 cores cleanly)!
    const uint32_t q_splits = (num_slots <= 3u) ? 4u : (num_slots <= 7u) ? 2u : 1u;
    const uint32_t q_per_core = 4u / q_splits;
    const uint32_t cores_per_slot = 8u * q_splits;
    const uint32_t n_groups = num_slots * cores_per_slot;
    const uint32_t nc = c.num_cores;
    const uint32_t q_slot_b = (num_slots > 8u) ? 8192u : 16384u;
    const uint32_t kv_slot_b = (num_slots > 8u) ? 2048u : 8192u;

    // 1. Scatter Q, K, V directly into contiguous [sub][128] layouts on owner cores!
    for (uint32_t i = 0u; i < (q1 - q0); ++i) {
        const uint32_t g = ch + 8u * (q0 + i);
        const uint32_t src_l1 = GL_LOCAL_OUT_ADDR + i * out_stride;
        if (g < 256u) {
            const uint32_t qh = g >> 3;
            const uint32_t d_in = g & 7u;
            const uint32_t hk = qh >> 2;
            const uint32_t q_in = qh & 3u;
            const uint32_t sp = q_in / q_per_core;
            const uint32_t q_loc = q_in - sp * q_per_core;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t s = meta->slot_id[r];
                const uint32_t rc = meta->slot_rc[s];
                const uint32_t sub = r - meta->slot_r0[s];
                const uint32_t grp = s * cores_per_slot + hk * q_splits + sp;
                const uint32_t dst_c = grp % nc;
                const uint32_t g_sl = grp / nc;
                noc0_write_nb(c.all_coords[dst_c], kRawQL1 + g_sl * q_slot_b + (q_loc * rc + sub) * 512u + d_in * 64u,
                              src_l1 + r * 64u, 64u);
            }
        } else if (g < 320u) {
            const uint32_t hk = (g - 256u) >> 3;
            const uint32_t d_in = g & 7u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t s = meta->slot_id[r];
                const uint32_t sub = r - meta->slot_r0[s];
                for (uint32_t sp = 0u; sp < q_splits; ++sp) {
                    const uint32_t grp = s * cores_per_slot + hk * q_splits + sp;
                    const uint32_t dst_c = grp % nc;
                    const uint32_t g_sl = grp / nc;
                    noc0_write_nb(c.all_coords[dst_c], kRawKL1 + g_sl * kv_slot_b + sub * 512u + d_in * 64u,
                                  src_l1 + r * 64u, 64u);
                }
            }
        } else {
            const uint32_t hk = (g - 320u) >> 3;
            const uint32_t d_in = g & 7u;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t s = meta->slot_id[r];
                const uint32_t sub = r - meta->slot_r0[s];
                for (uint32_t sp = 0u; sp < q_splits; ++sp) {
                    const uint32_t grp = s * cores_per_slot + hk * q_splits + sp;
                    const uint32_t dst_c = grp % nc;
                    const uint32_t g_sl = grp / nc;
                    noc0_write_nb(c.all_coords[dst_c], kRawVL1 + g_sl * kv_slot_b + sub * 512u + d_in * 64u,
                                  src_l1 + r * 64u, 64u);
                }
            }
        }
    }
    noc0_wait_writes();
    sync_chip();

    // 2. Active groups: QK-norm + RoPE + FlashAttention over [slot_ring[s], block[s]] -> direct GL_DSCR_PF_ACT!
    if (rank < n_groups) {
        auto *qn_w = (float *)GL_QKV_L1_ADDR;
        auto *kn_w = (float *)(GL_QKV_L1_ADDR + 512u);
        noc0_read_sync(c.dram0_noc0, DL.q_norm_dram, uint32_t(qn_w), GL_HEAD_DIM * 4u);
        noc0_read_sync(c.dram0_noc0, DL.k_norm_dram, uint32_t(kn_w), GL_HEAD_DIM * 4u);
    }
    for (uint32_t grp = rank, g_sl = 0u; grp < n_groups; grp += nc, ++g_sl) {
        const uint32_t s = grp / cores_per_slot;
        const uint32_t rem_c = grp - s * cores_per_slot;
        const uint32_t hk = rem_c / q_splits;
        const uint32_t sp = rem_c - hk * q_splits;
        const uint32_t q_base_in = sp * q_per_core;
        const uint32_t r0 = meta->slot_r0[s];
        const uint32_t rc = meta->slot_rc[s]; // <= 16
        const uint32_t ctx_len = meta->slot_ctx_len[s];
        const auto *qn_w = (const float *)GL_QKV_L1_ADDR;
        const auto *kn_w = (const float *)(GL_QKV_L1_ADDR + 512u);

        const uint32_t raw_q_base = kRawQL1 + g_sl * q_slot_b;
        const uint32_t raw_k_base = kRawKL1 + g_sl * kv_slot_b;
        const uint32_t raw_v_base = kRawVL1 + g_sl * kv_slot_b;
        auto *bk = (uint16_t *)kBlkKL1;
        auto *bv = (uint16_t *)kBlkVL1;
        for (uint32_t sub = 0u; sub < rc; ++sub) {
            const uint32_t r = r0 + sub;
            auto *kp = (float *)(raw_k_base + sub * 512u);
            const auto *vp = (const float *)(raw_v_base + sub * 512u);
            qk_norm_and_rope_128_w(kp, kn_w, 0u, rcos_all + r * 64u, rsin_all + r * 64u);
            for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) {
                bk[sub * GL_HEAD_DIM + d] = gl_rv::f32_to_bf16(kp[d]);
                bv[sub * GL_HEAD_DIM + d] = gl_rv::f32_to_bf16(vp[d]);
            }
            for (uint32_t q_loc = 0u; q_loc < q_per_core; ++q_loc) {
                auto *qp = (float *)(raw_q_base + (q_loc * rc + sub) * 512u);
                qk_norm_and_rope_128_w(qp, qn_w, 0u, rcos_all + r * 64u, rsin_all + r * 64u);
            }
        }
        FENCE();

        // Pack all q_per_core*rc queries (<= 32) into contiguous groups of <= 8 rows!
        const uint32_t tot_q = q_per_core * rc;
        const uint32_t n_qblk = (tot_q + 7u) >> 3;
        auto *q_flat = (float *)(GL_W_RING_ADDR + 0x10000u); // <= 16 KiB
        auto *sts = (FaPartial *)(GL_W_RING_ADDR + 0x14000u); // 32 * 528 = 16.9 KiB
        uint32_t q_win_lo[32]{}, q_win_hi[32]{};
        uint32_t qi = 0u;
        for (uint32_t q_loc = 0u; q_loc < q_per_core; ++q_loc) {
            for (uint32_t sub = 0u; sub < rc; ++sub, ++qi) {
                const auto *src_u32 = (const uint32_t *)(raw_q_base + (q_loc * rc + sub) * 512u);
                auto *dst_u32 = (uint32_t *)(q_flat + qi * GL_HEAD_DIM);
                for (uint32_t k = 0u; k < 128u; ++k) dst_u32[k] = src_u32[k];
                const uint32_t q_pos = meta->pos[r0 + sub];
                q_win_lo[qi] = (q_pos >= GL_DFLASH_BATCH_RING_SIZE) ? (q_pos - GL_DFLASH_BATCH_RING_SIZE + 1u) : 0u;
                q_win_hi[qi] = ctx_len;
                sts[qi].m = -1e30f;
                sts[qi].l = 0.0f;
                for (uint32_t d = 0u; d < GL_HEAD_DIM; ++d) sts[qi].o[d] = 0.0f;
            }
        }
        constexpr uint32_t kQTiledBase = GL_LOCAL_OUT_ADDR + 0xC000u; // 4 * 2 KiB = 8 KiB
        for (uint32_t qb = 0u; qb < n_qblk; ++qb) {
            const uint32_t q_cnt = (tot_q - qb * 8u < 8u) ? (tot_q - qb * 8u) : 8u;
            fa_pack_q_tiled_bf16(q_flat + qb * 8u * GL_HEAD_DIM, q_cnt, kQTiledBase + qb * 2048u);
        }

        const uint32_t ctx_start =
            (ctx_len > GL_DFLASH_BATCH_RING_SIZE) ? (ctx_len - GL_DFLASH_BATCH_RING_SIZE) : 0u;
        const uint32_t ring_s = meta->slot_ring_id[s];
        const uint32_t slot_ring_base =
            df.kv_ring_batch_base + dl * GL_DFLASH_BATCH_LAYER_KV_BYTES + ring_s * GL_DFLASH_BATCH_SLOT_KV_BYTES;
        const uint32_t src_noc0 = c.dram_ch_noc0[hk];
        constexpr uint32_t kDfKvBuf0 = GL_W_RING_ADDR + 0x20000u; // 32 KiB (K +16K V)
        constexpr uint32_t kDfKvBuf1 = GL_W_RING_ADDR + 0x28000u; // 32 KiB (double-buffered!)

        auto issue_ring_blk = [&](uint32_t c_pos, uint32_t buf_l1, uint32_t &out_nt) {
            const uint32_t slot0 = c_pos & (GL_DFLASH_BATCH_RING_SIZE - 1u);
            const uint32_t until_wrap = GL_DFLASH_BATCH_RING_SIZE - slot0;
            uint32_t nt = ctx_len - c_pos;
            if (nt > 64u) nt = 64u;
            if (nt > until_wrap) nt = until_wrap;
            noc0_read_kv_pair_nb2(src_noc0, slot_ring_base + slot0 * 256u, slot_ring_base + 131072u + slot0 * 256u,
                                  buf_l1, buf_l1 + 16384u, nt * 256u, nt * 256u);
            out_nt = nt;
        };

        if (ctx_start < ctx_len) {
            uint32_t cur = ctx_start, cur_nt = 0u, step = 0u;
            issue_ring_blk(cur, kDfKvBuf0, cur_nt);
            while (cur < ctx_len) {
                noc0_wait_kv_pair();
                const uint32_t cur_buf = (step & 1u) ? kDfKvBuf1 : kDfKvBuf0;
                const uint32_t nxt_cur = cur + cur_nt;
                uint32_t nxt_nt = 0u;
                if (nxt_cur < ctx_len) {
                    issue_ring_blk(nxt_cur, (step & 1u) ? kDfKvBuf0 : kDfKvBuf1, nxt_nt);
                }
                const auto *k_u32 = (const uint32_t *)cur_buf;
                const auto *v_u32 = (const uint32_t *)(cur_buf + 16384u);
                if (cur_nt >= 8u) {
                    for (uint32_t qb = 0u; qb < n_qblk; ++qb) {
                        const uint32_t q_off = qb * 8u;
                        const uint32_t q_cnt = (tot_q - q_off < 8u) ? (tot_q - q_off) : 8u;
                        fa_scan_block_fpu(kQTiledBase + qb * 2048u, k_u32, v_u32, cur_nt, cur, q_cnt, kDflashAttnScale,
                                          q_win_lo + q_off, q_win_hi + q_off, sts + q_off);
                    }
                } else {
                    for (uint32_t q = 0u; q < tot_q; ++q) {
                        const uint32_t lo = (cur > q_win_lo[q]) ? cur : q_win_lo[q];
                        const uint32_t hi = cur + cur_nt;
                        if (lo < hi) {
                            const uint32_t off = lo - cur;
                            fa_scan_block_1q_scale(q_flat + q * GL_HEAD_DIM, k_u32 + off * 64u, v_u32 + off * 64u,
                                                   hi - lo, kDflashAttnScale, sts[q]);
                        }
                    }
                }
                cur = nxt_cur;
                cur_nt = nxt_nt;
                ++step;
            }
        }

        // Non-causal block attention over slot s's own rc tokens!
        const auto *bk_u32 = (const uint32_t *)kBlkKL1;
        const auto *bv_u32 = (const uint32_t *)kBlkVL1;
        if (rc >= 8u) {
            uint32_t b_lo[8], b_hi[8];
            for (uint32_t k = 0u; k < 8u; ++k) { b_lo[k] = 0u; b_hi[k] = rc; }
            for (uint32_t qb = 0u; qb < n_qblk; ++qb) {
                const uint32_t q_off = qb * 8u;
                const uint32_t q_cnt = (tot_q - q_off < 8u) ? (tot_q - q_off) : 8u;
                fa_scan_block_fpu(kQTiledBase + qb * 2048u, bk_u32, bv_u32, rc, 0u, q_cnt, kDflashAttnScale, b_lo,
                                  b_hi, sts + q_off);
            }
        } else {
            for (uint32_t q = 0u; q < tot_q; ++q) {
                fa_scan_block_1q_scale(q_flat + q * GL_HEAD_DIM, bk_u32, bv_u32, rc, kDflashAttnScale, sts[q]);
            }
        }

        // Pack normalized BF16 output for q_per_core Q heads x rc tokens -> write directly to 8-bank GL_DSCR_PF_ACT!
        // Note: keep qn_w/kn_w at GL_QKV_L1_ADDR+0x0000..0x0400 intact across g_sl iterations -> stage at +0x1000!
        auto *out_bf16 = (uint16_t *)(GL_QKV_L1_ADDR + 0x1000u);
        for (uint32_t q_loc = 0u; q_loc < q_per_core; ++q_loc) {
            for (uint32_t sub = 0u; sub < rc; ++sub) {
                const uint32_t q = q_loc * rc + sub;
                const float inv_l = (sts[q].l > 0.0f) ? gl_rv::fast_rcp(sts[q].l) : 0.0f;
                for (uint32_t ds = 0u; ds < 8u; ++ds) {
                    uint16_t *dst = out_bf16 + ((q_loc * 8u + ds) * rc + sub) * 16u;
                    const float *op = sts[q].o + ds * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(op[k] * inv_l);
                }
            }
        }
        FENCE();
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t q_loc = 0u; q_loc < q_per_core; ++q_loc) {
            const uint32_t qh = hk * 4u + q_base_in + q_loc;
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                const uint32_t g = qh * 8u + ds;
                const uint32_t kc = g >> 7;
                const uint32_t lt = g & 127u;
                const uint32_t first_t = kc * 128u;
                const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
                const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
                const uint32_t base_l1 = GL_QKV_L1_ADDR + 0x1000u + (q_loc * 8u + ds) * rc * 32u;
                for (uint32_t sub = 0u; sub < rc; ++sub) {
                    const uint32_t r = r0 + sub;
                    const uint32_t nb = r >> 3;
                    const uint32_t lr = r & 7u;
                    noc1_write_nb(dst_noc1, chunk_dram + (nb * 128u + lt) * 256u + lr * 32u, base_l1 + sub * 32u, 32u,
                                  wr_issued, kc & 3u);
                }
            }
        }
        noc1_wait_writes(wr_issued);
    }
    sync_chip();
}

[[gnu::noinline]] static void run_dflash_step_batch() {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDecCmd &cmd = cmd_rw();
    const volatile GlDflashDesc &df = dflash_ro();
    const uint32_t m_rows = cmd.m_rows; // B * K <= 32
    const uint32_t NB = (m_rows + 7u) >> 3;
    const uint32_t row_stride = NB * 8u;
    const uint32_t ch = c.dram_bank;
    const uint32_t rank = c.core_rank;

    g_x_ready_ep = 0u;
    g_rect_done_ep = 0u;
    for (uint32_t b = 0u; b < 8u; ++b) {
        *(volatile uint32_t *)(kPf64XReadyL1 + b * 16u) = 0u;
    }
    for (uint32_t i = 0u; i < 120u; ++i) {
        ((volatile uint32_t *)(kRectDoneL1 + i * 16u))[0] = 0u;
    }
    FENCE();

    if (rank == 0u) {
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_B32_META, kB32MetaL1, sizeof(GlBatch32Meta));
        const uint32_t rope_bytes = m_rows * 64u * 4u;
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_ROPE, kPf64RopeCosL1, rope_bytes);
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_ROPE + GL_DSCR_PF_ROPE_SIN_OFF, kPf64RopeSinL1,
                       rope_bytes);
        noc0_mcast_all(kB32MetaL1, kB32MetaL1, sizeof(GlBatch32Meta), false);
        noc0_mcast_all(kPf64RopeCosL1, kPf64RopeCosL1, rope_bytes, false);
        noc0_mcast_all(kPf64RopeSinL1, kPf64RopeSinL1, rope_bytes, false);
    }
    sync_chip();
    const auto *meta = (const GlBatch32Meta *)kB32MetaL1;

    uint32_t d0 = 0u, d1 = 0u;
    my_bank_range(GL_DIM_SPB, d0, d1);
    const uint32_t n_dim = d1 - d0;

    // Compact B+1 noise load: host wrote B anchor rows [0..B-1] + 1 shared mask row [B]!
    const uint32_t num_slots = meta->num_slots;
    auto *mask_tmp = (uint32_t *)GL_QKV_L1_ADDR;
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_X_IN + (num_slots * GL_DIM + g * 16u) * 4u,
                       uint32_t(mask_tmp), 64u);
        for (uint32_t s = 0u; s < num_slots; ++s) {
            const uint32_t r0 = meta->slot_r0[s];
            const uint32_t rc = meta->slot_rc[s];
            noc0_read_sync(c.dram0_noc0, c.scratch_dram_addr + GL_DSCR_PF_X_IN + (s * GL_DIM + g * 16u) * 4u,
                           kPf64ResidL1 + (i * row_stride + r0) * 64u, 64u);
            for (uint32_t sub = 1u; sub < rc; ++sub) {
                auto *dst = (uint32_t *)(kPf64ResidL1 + (i * row_stride + r0 + sub) * 64u);
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = mask_tmp[k];
            }
        }
    }
    sync_chip();

    uint32_t p0 = 0u, p1 = 0u;
    my_bank_range(GL_INTER_SPB, p0, p1);
    const uint32_t n_pairs = p1 - p0;

    for (uint32_t dl = 0u; dl < df.num_layers; ++dl) {
        const volatile GlDflashLayerDesc &DL = df.layers[dl];

        pf64_rmsnorm((const float *)kPf64ResidL1, DL.norm_in_dram, 1e-5f, m_rows, NB, false, true);
        dflash_compute_hnorm_nb(m_rows, NB, n_dim);
        dflash_conv_prepare_batch(DL.attn_conv_proj_dram, DL.attn_conv_base_dram, DL.conv_sb, DL.attn_fmt, m_rows, NB,
                                  meta);
        dflash_run_attention_batch(DL, dl, m_rows, NB, meta);
        pf64_mvmul_kchunked(DL.o_proj_dram, d0, d1, GL_Q_DIM >> 4, DL.o_sb, DL.attn_fmt, NB);
        dflash_conv_finish_add_batch(DL.attn_conv_base_dram, m_rows, NB, meta);
        sync_chip();

        pf64_rmsnorm((const float *)kPf64ResidL1, DL.norm_post_attn_dram, 1e-5f, m_rows, NB, false, true);
        dflash_compute_hnorm_nb(m_rows, NB, n_dim);
        dflash_conv_prepare_batch(DL.mlp_conv_proj_dram, DL.mlp_conv_base_dram, DL.conv_sb, DL.attn_fmt, m_rows, NB,
                                  meta);

        pf64_mvmul_kchunked(DL.mlp_gu_dram, p0 * 2u, p1 * 2u, GL_DIM >> 4, DL.gu_sb, DL.mlp_fmt, NB);
        const uint32_t gu_strip_bytes = NB * 512u;
        const uint32_t out_pair_bytes = NB * 256u;
        run_local_vec(GL_VEC_SWIGLU_BF16, n_pairs, NB * 8u, GL_LOCAL_OUT_ADDR, GL_LOCAL_OUT_ADDR + gu_strip_bytes,
                      GL_QKV_L1_ADDR, 2u * gu_strip_bytes, 2u * gu_strip_bytes, out_pair_bytes);
        if (m_rows < row_stride) {
            for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
                auto *z = (uint32_t *)(GL_QKV_L1_ADDR + pi * out_pair_bytes + m_rows * 32u);
                const uint32_t nw = (row_stride - m_rows) * 8u;
                for (uint32_t k = 0u; k < nw; ++k) z[k] = 0u;
            }
        }
        FENCE();
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        for (uint32_t pi = 0u; pi < n_pairs; ++pi) {
            const uint32_t g = ch + 8u * (p0 + pi);
            const uint32_t kc = g >> 7;
            const uint32_t lt = g & 127u;
            const uint32_t first_t = kc * 128u;
            const uint32_t ct = (GL_INTER_STRIPS - first_t < 128u) ? (GL_INTER_STRIPS - first_t) : 128u;
            const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB * 256u;
            const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
            const uint32_t pair_l1 = GL_QKV_L1_ADDR + pi * out_pair_bytes;
            for (uint32_t nb = 0u; nb < NB; ++nb) {
                noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, pair_l1 + nb * 256u, 256u, wr_issued,
                              kc & 3u);
            }
        }
        noc1_wait_writes(wr_issued);
        sync_chip();

        pf64_mvmul_kchunked(DL.mlp_down_dram, d0, d1, GL_INTER >> 4, DL.down_sb, DL.mlp_fmt, NB);
        dflash_conv_finish_add_batch(DL.mlp_conv_base_dram, m_rows, NB, meta);
        sync_chip();
    }

    // Final drafter norm -> save ONLY the n_drafts rows to GL_DSCR_PF_X_IN + compact NB_lmh GL_DSCR_PF_ACT!
    uint8_t draft_rows[GL_MAX_M32]{};
    uint32_t n_drafts = 0u;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        if (r != meta->slot_r0[meta->slot_id[r]]) {
            draft_rows[n_drafts++] = uint8_t(r);
        }
    }
    const uint32_t NB_lmh = (n_drafts + 7u) >> 3;
    pf64_rmsnorm((const float *)kPf64ResidL1, df.norm_dram, 1e-5f, m_rows, NB, false, false);
    dflash_compute_hnorm_nb(m_rows, NB, n_dim);
    auto *lmh_bf16 = (uint16_t *)GL_QKV_L1_ADDR;
    const uint32_t lmh_bf16_stride = NB_lmh * 128u;
    for (uint32_t i = 0u; i < n_dim; ++i) {
        uint16_t *sdst = lmh_bf16 + i * lmh_bf16_stride;
        for (uint32_t dr = 0u; dr < NB_lmh * 8u; ++dr) {
            uint16_t *dst = sdst + dr * 16u;
            if (dr < n_drafts) {
                const float *src = (const float *)(kDf16HNormL1 + (i * row_stride + draft_rows[dr]) * 64u);
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(src[k]);
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
            }
        }
    }
    FENCE();
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    for (uint32_t i = 0u; i < n_dim; ++i) {
        const uint32_t g = ch + 8u * (d0 + i);
        for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
            noc1_write_nb(c.dram0_noc1,
                          c.scratch_dram_addr + GL_DSCR_PF_X_IN + (dr * GL_DIM + g * 16u) * 4u,
                          kDf16HNormL1 + (i * row_stride + draft_rows[dr]) * 64u, 64u, wr_issued, 0u);
        }
        const uint32_t kc = g >> 7;
        const uint32_t lt = g & 127u;
        const uint32_t first_t = kc * 128u;
        const uint32_t ct = (GL_DIM_STRIPS - first_t < 128u) ? (GL_DIM_STRIPS - first_t) : 128u;
        const uint32_t chunk_dram = c.scratch_dram_addr + GL_DSCR_PF_ACT + first_t * NB_lmh * 256u;
        const uint32_t dst_noc1 = c.dram_ch_noc1[kc & 7u];
        const uint32_t strip_l1 = GL_QKV_L1_ADDR + i * (NB_lmh * 256u);
        for (uint32_t nb = 0u; nb < NB_lmh; ++nb) {
            noc1_write_nb(dst_noc1, chunk_dram + (nb * ct + lt) * 256u, strip_l1 + nb * 256u, 256u, wr_issued,
                          kc & 3u);
        }
    }
    noc1_wait_writes(wr_issued);
    sync_chip();

    // Shared Target LM Head (compact NB_lmh!) + Parallel On-Device Top-16 Reduction across Cores 0..n_drafts-1!
    if ((cmd.flags & 2u) != 0u) {
        auto *t16_ord  = (int32_t *)(GL_QKV_L1_ADDR + 0x0000u);  // <= 64*16*4 = 4 KiB
        auto *t16_id   = (uint32_t *)(GL_QKV_L1_ADDR + 0x1000u); // 4 KiB
        auto *t16_bits = (uint32_t *)(GL_QKV_L1_ADDR + 0x2000u); // 4 KiB
        int32_t min_ord[GL_MAX_M32];
        uint32_t min_idx[GL_MAX_M32];
        for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
            min_ord[dr] = -0x7FFFFFFF;
            min_idx[dr] = 0u;
            for (uint32_t j = 0u; j < GL_DFLASH_TOP_K; ++j) {
                t16_ord[dr * GL_DFLASH_TOP_K + j] = -0x7FFFFFFF;
                t16_id[dr * GL_DFLASH_TOP_K + j] = 0u;
                t16_bits[dr * GL_DFLASH_TOP_K + j] = 0xFF7FFFFFu;
            }
        }

        uint32_t v0 = 0u, v1 = 0u;
        my_bank_range(GL_VOCAB_SPB, v0, v1);
        const uint32_t max_lmh_chunk = (NB_lmh > 4u) ? 24u : 48u; // <= 98,304 B <= 112 KiB
        const uint32_t n_v = v1 - v0;
        const uint32_t lmh_strip_stride = NB_lmh * 512u;
        for (uint32_t off = 0u; off < n_v; off += max_lmh_chunk) {
            const uint32_t cnt = (n_v - off < max_lmh_chunk) ? (n_v - off) : max_lmh_chunk;
            pf64_mvmul_kchunked(c.lmhead_dram, v0 + off, v0 + off + cnt, GL_DIM >> 4, c.lmhead_sb, c.lmhead_fmt,
                                NB_lmh);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t g = ch + 8u * (v0 + off + i);
                const uint32_t tok_base = g * 16u;
                const uint32_t strip_l1 = GL_LOCAL_OUT_ADDR + i * lmh_strip_stride;
                for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
                    const auto *ru = (const uint32_t *)(strip_l1 + dr * 64u);
                    int32_t cur_min = min_ord[dr];
                    uint32_t cur_min_i = min_idx[dr];
                    int32_t *ro = t16_ord + dr * GL_DFLASH_TOP_K;
                    uint32_t *ri = t16_id + dr * GL_DFLASH_TOP_K;
                    uint32_t *rb = t16_bits + dr * GL_DFLASH_TOP_K;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t tid = tok_base + k;
                        if (tid < GL_VOCAB_SIZE) {
                            const uint32_t u = ru[k];
                            const int32_t o = f32_ord_bits(u);
                            if (o > cur_min) {
                                ro[cur_min_i] = o;
                                ri[cur_min_i] = tid;
                                rb[cur_min_i] = u;
                                int32_t nm = ro[0];
                                uint32_t ni = 0u;
                                for (uint32_t j = 1u; j < GL_DFLASH_TOP_K; ++j) {
                                    if (ro[j] < nm) { nm = ro[j]; ni = j; }
                                }
                                cur_min = nm;
                                cur_min_i = ni;
                            }
                        }
                    }
                    min_ord[dr] = cur_min;
                    min_idx[dr] = cur_min_i;
                }
            }
        }
        sync_chip();

        auto *t16_out = (GlTop16Entry *)(GL_QKV_L1_ADDR + 0x3000u); // <= 64 * 128 = 8 KiB
        for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
            for (uint32_t j = 0u; j < GL_DFLASH_TOP_K; ++j) {
                const uint32_t idx = dr * GL_DFLASH_TOP_K + j;
                t16_out[idx].id = t16_id[idx];
                const float raw_v = gl_rv::bits_f32(t16_bits[idx]);
                t16_out[idx].val = (t16_ord[idx] > -0x7FFFFFFF)
                                       ? (kLogitSoftcap * gl_rv::fast_tanh(raw_v * kLogitPreScale))
                                       : -1e30f;
            }
        }
        FENCE();
        for (uint32_t dr = 0u; dr < n_drafts; ++dr) {
            noc0_write_nb(c.all_coords[dr], GL_W_RING_ADDR + rank * 128u, GL_QKV_L1_ADDR + 0x3000u + dr * 128u, 128u);
        }
        noc0_wait_writes();
        sync_chip();

        if (rank < n_drafts) {
            const uint32_t n_cand = c.num_cores * GL_DFLASH_TOP_K; // 1,920
            auto *cands = (GlTop16Entry *)GL_W_RING_ADDR;
            auto *gtop = (GlTop16Entry *)(GL_QKV_L1_ADDR + 0x5000u);
            for (uint32_t k = 0u; k < GL_DFLASH_TOP_K; ++k) {
                uint32_t best_j = 0u;
                float best_v = -1e30f;
                for (uint32_t j = 0u; j < n_cand; ++j) {
                    if (cands[j].val > best_v) {
                        best_v = cands[j].val;
                        best_j = j;
                    }
                }
                gtop[k] = cands[best_j];
                cands[best_j].val = -1e30f;
            }
            FENCE();
            noc1_write_sync(c.dram0_noc1, c.scratch_dram_addr + GL_DSCR_TOP_OUT + rank * 128u,
                            GL_QKV_L1_ADDR + 0x5000u, 128u, 0u);
        }
        sync_chip();
    }
}

// Standalone MVMUL test (verifies K=4096, 6656, 19968 on P150 silicon against CPU reference!)
static void run_mvmul_test() {
    const volatile GlDecCfg &c = cfg_ro();
    const volatile GlDecCmd &cmd = cmd_rw();
    const uint32_t R = (cmd.m_rows == 1u) ? 1u : 8u;
    const uint32_t ch = c.dram_bank;
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(cmd.test_spb, s0, s1);
    run_mvmul_range(cmd.test_dram_addr, s0, s1, cmd.test_k_tiles, cmd.test_strip_bytes, cmd.test_wfmt, R);
    // Write outputs to GL_DSCR_LOGITS on DRAM ch 0 for host verification
    for (uint32_t i = 0u; i < (s1 - s0); ++i) {
        const uint32_t g = ch + 8u * (s0 + i);
        for (uint32_t r = 0u; r < cmd.m_rows; ++r) {
            noc1_write_sync(c.dram0_noc1,
                            c.scratch_dram_addr + GL_DSCR_LOGITS + (r * cmd.test_spb * 8u * 16u + g * 16u) * 4u,
                            GL_LOCAL_OUT_ADDR + (i * R + r) * 64u, 64u, 0u);
        }
    }
    sync_chip();
}

} // namespace

extern "C" uint8_t __bss_start[];
extern "C" uint8_t __bss_end[];

extern "C" void brisc_main() {
    disable_dcache_and_sg();
    for (uint8_t *p = __bss_start; p < __bss_end; ++p) {
        *p = 0u;
    }
    g_sync_epoch = 0u;
    g_worker_seq = 0u;
    g_mvmul_cfg_key = 0xFFFFFFFFu;
    const volatile GlDecCfg &c = cfg_ro();
    g_my_noc0 = PHYS_RD32(kNoc0 + NOC_ID_LOGICAL) & 0xFFFu;
    g_my_noc1 = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;

    // Host zeroes GL_SYNC_ARR_ADDR, GL_SYNC_GO_ADDR, and GL_CMD_ADDR before releasing BRISC!
    boot_workers();
    sync_chip();

    // Signal ready to host (done = 1 while go = 0? No: wait for go != seen)
    volatile GlDecCmd &cmd = cmd_rw();
    if (c.core_rank == 0u) {
        cmd.done = 0xCAFEBABEu;
        FENCE();
    }

    uint32_t seen = 0u;
    for (;;) {
        if (c.core_rank == 0u) {
            while (cmd.go == seen) {
                FENCE();
            }
            seen = cmd.go;
            // Broadcast entire GlDecCmd to all 120 cores!
            noc0_mcast_all(GL_CMD_ADDR, GL_CMD_ADDR, sizeof(GlDecCmd), false);
        } else {
            while (cmd.go == seen) {
                FENCE();
            }
            seen = cmd.go;
        }
        sync_chip();

        const uint32_t t0 = wall_clock();
        const uint32_t op = cmd.cmd;
        if (op == GL_CMD_STOP) {
            volatile GlMailbox &m = mb();
            m.cmd = GL_WCMD_STOP;
            FENCE();
            m.go = ++g_worker_seq;
            FENCE();
            sync_chip();
            if (c.core_rank == 0u) {
                cmd.done = seen;
                FENCE();
            }
            for (;;) {
            }
        } else if (op == GL_CMD_PING) {
            sync_chip();
        } else if (op == GL_CMD_MVMUL_TEST) {
            run_mvmul_test();
        } else if (op == GL_CMD_DECODE_STEP) {
            run_decode_step();
        } else if (op == GL_CMD_DFLASH_APPEND_CTX) {
            run_dflash_append_ctx();
        } else if (op == GL_CMD_DFLASH_STEP) {
            if (cmd.m_rows > GL_MAX_M) {
                run_dflash_step_16();
            } else {
                run_dflash_step();
            }
        } else if (op == GL_CMD_PREFILL_64) {
            run_prefill_128();
        } else if (op == GL_CMD_DECODE_BATCH32) {
            run_decode_batch32();
        } else if (op == GL_CMD_DFLASH_APPEND_CTX_BATCH) {
            run_dflash_append_ctx_batch();
        } else if (op == GL_CMD_DFLASH_STEP_BATCH) {
            run_dflash_step_batch();
        }
        sync_chip();
        const uint32_t cyc = wall_clock() - t0;
        if (c.core_rank == 0u) {
            cmd.cycles = cyc;
            FENCE();
            cmd.done = seen;
            FENCE();
        }
    }
}
