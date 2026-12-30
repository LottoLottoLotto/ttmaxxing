// Bare-metal 120-core BRISC firmware for DiffusionGemma-26B-A4B-it on 1x Tenstorrent Blackhole P150a.
// Supports Causal Encoder (SWA 1024 + FA k_eq_v BFP8 KV) & Bidirectional 256-tok Block-Diffusion Decoder
// with Self-Conditioning, Grouped 128-Expert BFP4 MoE, and On-Device Fused LM-Head + EntropyBound Sampler.
// Zero TT-Metal, zero fdiv/fsqrt/fcvt.w.s/rtz!

#include <cstdint>

#include "ckernel_ops.h"
#include "dg_common.h"
#include "fw.h"
#include "gl_math_rv.h"

namespace {

constexpr uint32_t kSoftReset      = 0xFFB121B0u;
constexpr uint32_t kNcriscPc       = 0xFFB12238u;
constexpr uint32_t kTrisc0Pc       = 0xFFB12228u;
constexpr uint32_t kTrisc1Pc       = 0xFFB1222Cu;
constexpr uint32_t kTrisc2Pc       = 0xFFB12230u;
constexpr uint32_t kTriscPcOvr     = 0xFFB12234u;
constexpr uint32_t kNcriscPcOvr    = 0xFFB1223Cu;
constexpr uint32_t kSubResetBits   = (1u << 12) | (1u << 13) | (1u << 14) | (1u << 18);

constexpr uint32_t kNoc0           = 0xFFB20000u;
constexpr uint32_t kNoc1           = 0xFFB30000u;
constexpr uint32_t kNoc0WrAck      = 0xFFB20204u;
constexpr uint32_t kNoc0RdResp     = 0xFFB20208u;
constexpr uint32_t kNoc0PostedSent = 0xFFB2022Cu;
constexpr uint32_t kNoc0NodeId     = 0xFFB2002Cu;
constexpr uint32_t kNoc1WrAck      = 0xFFB30204u;
constexpr uint32_t kNoc1RdResp     = 0xFFB30208u;
constexpr uint32_t kNoc1PostedSent = 0xFFB3022Cu;
constexpr uint32_t kNoc1NodeId     = 0xFFB3002Cu;
constexpr uint32_t kNoc0RetIdBase  = 0xFFB20240u;
constexpr uint32_t kNoc1RetIdBase  = 0xFFB30240u;

constexpr float kRmsEps     = 1e-6f;
constexpr float kInvDim     = 1.0f / 2816.0f;
constexpr float kInvSqrtDim = 0.018844459036110225f; // 2816^-0.5
constexpr float kInvSwaHd   = 1.0f / 256.0f;
constexpr float kInvFaHd    = 1.0f / 512.0f;

static uint32_t g_my_noc0 = 0u;
static uint32_t g_my_noc1 = 0u;
static uint32_t g_sync_ep = 0u;
static uint32_t g_worker_seq = 0u;
static uint32_t g_mvmul_cfg_key = 0xFFFFFFFFu;

static inline const volatile DgCfg &cfg_ro() { return *(const volatile DgCfg *)DG_CFG_ADDR; }
static inline volatile DgCmd &cmd_rw() { return *(volatile DgCmd *)DG_CMD_ADDR; }
static inline const volatile DgLayerDesc &layer_ro(uint32_t l) {
    return ((const volatile DgLayerDesc *)DG_LAYERS_ADDR)[l];
}
static inline volatile DgMailbox &mb() { return *(volatile DgMailbox *)DG_MB_ADDR; }
static inline uint32_t wall_clock() { return PHYS_RD32(0xFFB121F0u); }

static inline uint16_t fast_f32_to_bf16(float f) {
    const uint32_t u = gl_rv::f32_bits(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float fast_bf16_to_f32(uint16_t b) {
    return gl_rv::bits_f32(uint32_t(b) << 16);
}

static inline float fast_logf(float x) {
    const uint32_t u = gl_rv::f32_bits(x);
    const int32_t e = int32_t((u >> 23) & 0xFFu) - 127;
    const float m = gl_rv::bits_f32((u & 0x007FFFFFu) | 0x3F800000u);
    const float y = (m - 1.0f) * gl_rv::fast_rcp(m + 1.0f);
    const float y2 = y * y;
    const float lm = 2.0f * y * (1.0f + y2 * (0.33333333f + y2 * (0.20000000f + y2 * 0.14285714f)));
    return float(e) * 0.69314718056f + lm;
}

static inline void disable_dcache_and_sg() {
    __asm__ volatile("csrrsi x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw\n\t"
                     "li t1, 0x40008\n\t"
                     "csrs 0x7c0, t1\n\t"
                     "csrrci x0, 0x7c0, 0x2\n\t"
                     "fence rw, rw"
                     ::: "t1", "memory");
}

static inline bool noc_id_idle(uint32_t noc_base, uint32_t id) {
    const uint32_t base = (noc_base == kNoc0) ? kNoc0RetIdBase : kNoc1RetIdBase;
    return (PHYS_RD32(base + id * 4u) & 0xFFu) == 0u;
}

static inline void noc0_read_raw(uint32_t src_noc0, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                 uint32_t tag = 8u, uint32_t vc = 0u) {
    if (bytes == 0u) return;
    const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_noc0);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, tag << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc0_read_chunked(uint32_t src_noc0, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                     uint32_t tag, uint32_t vc, uint32_t &rd_issued) {
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        while ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6u) {}
        const uint32_t ch = (bytes - off > 16384u) ? 16384u : (bytes - off);
        noc0_read_raw(src_noc0, src_addr + off, dst_l1 + off, ch, tag, vc);
        ++rd_issued;
    }
}

static inline void noc0_read_fast(uint32_t src_noc0, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u) return;
    uint32_t rdi = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(src_noc0, src_addr, dst_l1, bytes, 8u, 0u, rdi);
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
    while (!noc_id_idle(kNoc0, 8u)) {}
    FENCE();
}

static inline void noc0_write_posted(uint32_t dst_noc0, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u) return;
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x80u | (2u << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc0_write_acked(uint32_t dst_noc0, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u) return;
    uint32_t wr = PHYS_RD32(kNoc0WrAck);
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (2u << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    ++wr;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0WrAck) - wr) < 0) {}
    while (!noc_id_idle(kNoc0, 14u)) {}
    FENCE();
}

static inline void noc0_write_nb(uint32_t dst_noc0, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                 uint32_t &wr_issued, uint32_t vc = 0u) {
    if (bytes == 0u) return;
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t ch = (bytes - off > 16384u) ? 16384u : (bytes - off);
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc0WrAck)) >= 14u) {}
        const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc0);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        ++wr_issued;
    }
}

static inline void noc0_wait_writes(uint32_t wr_issued) {
    while (PHYS_RD32(kNoc0 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0WrAck) - wr_issued) < 0) {}
    while (!noc_id_idle(kNoc0, 14u)) {}
    FENCE();
}

static inline void noc1_write_posted(uint32_t dst_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u) return;
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc1);
    PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x80u | (3u << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc1_write_acked(uint32_t dst_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u) return;
    uint32_t wr = PHYS_RD32(kNoc1WrAck);
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc1);
    PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (3u << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    ++wr;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr) < 0) {}
    while (!noc_id_idle(kNoc1, 14u)) {}
    FENCE();
}

static inline void noc1_write_nb(uint32_t dst_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                 uint32_t &wr_issued, uint32_t vc = 0u) {
    if (bytes == 0u) return;
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t ch = (bytes - off > 16384u) ? 16384u : (bytes - off);
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 14u) {}
        const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc1);
        PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (((vc & 3u) | 1u) << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, ch);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        ++wr_issued;
    }
}

static inline void noc1_wait_writes(uint32_t wr_issued) {
    while (PHYS_RD32(kNoc1 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_issued) < 0) {}
    while (!noc_id_idle(kNoc1, 14u)) {}
    FENCE();
}

static inline void noc1_write_sync(uint32_t dst_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                   uint32_t vc = 0u) {
    uint32_t wr = PHYS_RD32(kNoc1WrAck);
    noc1_write_nb(dst_noc1, dst_addr, src_l1, bytes, wr, vc);
    noc1_wait_writes(wr);
}

static inline void noc0_mcast_all(uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    const volatile DgCfg &c = cfg_ro();
    if (c.num_cores <= 1u || bytes == 0u) return;
    const uint32_t base = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u;
    uint32_t posted = PHYS_RD32(kNoc0PostedSent);
    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        const uint32_t mcast_coord = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t ch = (bytes - off > 16384u) ? 16384u : (bytes - off);
            while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
            PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
            PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
            PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
            PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
            PHYS_WR32(base + NOC_RET_ADDR_HI, mcast_coord);
            PHYS_WR32(base + NOC_PACKET_TAG, 0u);
            PHYS_WR32(base + NOC_CTRL, kMcastCtrl);
            PHYS_WR32(base + NOC_AT_LEN_BE, ch);
            PHYS_WR32(base + NOC_CMD_CTRL, 1u);
            ++posted;
        }
    }
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted) < 0) {}
    FENCE();
}

// Single-NOC posted multicast helper for any sender core (use_noc1=false -> NOC0 VC4, true -> NOC1 VC4)
static inline void noc_mcast_any(bool use_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    const volatile DgCfg &c = cfg_ro();
    if (c.num_cores <= 1u || bytes == 0u) return;
    const uint32_t base = (use_noc1 ? kNoc1 : kNoc0) + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t my_coord = use_noc1 ? g_my_noc1 : g_my_noc0;
    const uint32_t ps_reg = use_noc1 ? kNoc1PostedSent : kNoc0PostedSent;
    constexpr uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u;
    uint32_t posted = PHYS_RD32(ps_reg);
    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        const uint32_t mc = use_noc1 ? (x0 | (y0 << 6) | (x1 << 12) | (y1 << 18))
                                     : (x1 | (y1 << 6) | (x0 << 12) | (y0 << 18));
        for (uint32_t off = 0u; off < bytes; off += 16384u) {
            const uint32_t ch = (bytes - off > 16384u) ? 16384u : (bytes - off);
            while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1 + off);
            PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
            PHYS_WR32(base + NOC_TARG_ADDR_HI, my_coord);
            PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr + off);
            PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
            PHYS_WR32(base + NOC_RET_ADDR_HI, mc);
            PHYS_WR32(base + NOC_PACKET_TAG, 0u);
            PHYS_WR32(base + NOC_CTRL, kMcastCtrl);
            PHYS_WR32(base + NOC_AT_LEN_BE, ch);
            PHYS_WR32(base + NOC_CMD_CTRL, 1u);
            ++posted;
        }
    }
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(ps_reg) - posted) < 0) {}
    FENCE();
}

// 2-level bank-tree barrier across all 120 cores
[[gnu::noinline]] static void sync_chip() {
    const volatile DgCfg &c = cfg_ro();
    const uint32_t ep = ++g_sync_ep;
    auto *go_w = (volatile uint32_t *)DG_SYNC_GO_ADDR;
    go_w[4] = ep;
    FENCE();
    if (c.bank_sub != 0u) {
        noc0_write_posted(c.bank_head_noc0, DG_SYNC_ARR_ADDR + c.bank_sub * 16u, DG_SYNC_GO_ADDR + 16u, 16u);
    } else {
        for (uint32_t s = 1u; s < c.bank_workers; ++s) {
            volatile uint32_t *arr = (volatile uint32_t *)(DG_SYNC_ARR_ADDR + s * 16u);
            while (*arr < ep) { FENCE(); }
        }
        if (c.core_rank != 0u) {
            noc0_write_posted(c.core0_noc0, DG_SYNC_ARR_ADDR + 256u + c.dram_bank * 16u, DG_SYNC_GO_ADDR + 16u, 16u);
        } else {
            for (uint32_t b = 1u; b < 8u; ++b) {
                volatile uint32_t *arr = (volatile uint32_t *)(DG_SYNC_ARR_ADDR + 256u + b * 16u);
                while (*arr < ep) { FENCE(); }
            }
            go_w[0] = ep;
            FENCE();
            noc0_mcast_all(DG_SYNC_GO_ADDR, DG_SYNC_GO_ADDR, 16u);
            return;
        }
    }
    while (go_w[0] < ep) { FENCE(); }
    FENCE();
}

// Dual-NOC (NOC0 + NOC1 simultaneous!) posted multicast with strict VC-4 FIFO sentinels!
[[gnu::noinline]] static void noc_mcast_dual_ep(uint32_t dst_addr, uint32_t src_l1, uint32_t bytes, uint32_t ep) {
    const volatile DgCfg &c = cfg_ro();
    auto *go_w = (volatile uint32_t *)DG_SYNC_GO_ADDR;
    const uint32_t base0 = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t base1 = kNoc1 + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u;
    const uint32_t half = (bytes >> 1) & ~15u;
    uint32_t posted0 = PHYS_RD32(kNoc0PostedSent);
    uint32_t posted1 = PHYS_RD32(kNoc1PostedSent);
    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        const uint32_t mc0 = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
        const uint32_t mc1 = x0 | (y0 << 6) | (x1 << 12) | (y1 << 18);
        uint32_t o0 = 0u, o1 = half;
        while (o0 < half || o1 < bytes) {
            if (o0 < half) {
                const uint32_t ch0 = (half - o0 > 16384u) ? 16384u : (half - o0);
                while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
                PHYS_WR32(base0 + NOC_TARG_ADDR_LO, src_l1 + o0);
                PHYS_WR32(base0 + NOC_TARG_ADDR_MID, 0u);
                PHYS_WR32(base0 + NOC_TARG_ADDR_HI, g_my_noc0);
                PHYS_WR32(base0 + NOC_RET_ADDR_LO, dst_addr + o0);
                PHYS_WR32(base0 + NOC_RET_ADDR_MID, 0u);
                PHYS_WR32(base0 + NOC_RET_ADDR_HI, mc0);
                PHYS_WR32(base0 + NOC_PACKET_TAG, 0u);
                PHYS_WR32(base0 + NOC_CTRL, kMcastCtrl);
                PHYS_WR32(base0 + NOC_AT_LEN_BE, ch0);
                PHYS_WR32(base0 + NOC_CMD_CTRL, 1u);
                ++posted0;
                o0 += ch0;
            }
            if (o1 < bytes) {
                const uint32_t ch1 = (bytes - o1 > 16384u) ? 16384u : (bytes - o1);
                while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
                PHYS_WR32(base1 + NOC_TARG_ADDR_LO, src_l1 + o1);
                PHYS_WR32(base1 + NOC_TARG_ADDR_MID, 0u);
                PHYS_WR32(base1 + NOC_TARG_ADDR_HI, g_my_noc1);
                PHYS_WR32(base1 + NOC_RET_ADDR_LO, dst_addr + o1);
                PHYS_WR32(base1 + NOC_RET_ADDR_MID, 0u);
                PHYS_WR32(base1 + NOC_RET_ADDR_HI, mc1);
                PHYS_WR32(base1 + NOC_PACKET_TAG, 0u);
                PHYS_WR32(base1 + NOC_CTRL, kMcastCtrl);
                PHYS_WR32(base1 + NOC_AT_LEN_BE, ch1);
                PHYS_WR32(base1 + NOC_CMD_CTRL, 1u);
                ++posted1;
                o1 += ch1;
            }
        }
    }
    go_w[0] = ep; go_w[1] = 0u; go_w[2] = 0u; go_w[3] = 0u;
    go_w[8] = ep; go_w[9] = 0u; go_w[10] = 0u; go_w[11] = 0u;
    FENCE();
    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        const uint32_t mc0 = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
        const uint32_t mc1 = x0 | (y0 << 6) | (x1 << 12) | (y1 << 18);
        while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(base0 + NOC_TARG_ADDR_LO, DG_SYNC_GO_ADDR);
        PHYS_WR32(base0 + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base0 + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(base0 + NOC_RET_ADDR_LO, DG_SYNC_GO_ADDR);
        PHYS_WR32(base0 + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base0 + NOC_RET_ADDR_HI, mc0);
        PHYS_WR32(base0 + NOC_PACKET_TAG, 0u);
        PHYS_WR32(base0 + NOC_CTRL, kMcastCtrl);
        PHYS_WR32(base0 + NOC_AT_LEN_BE, 16u);
        PHYS_WR32(base0 + NOC_CMD_CTRL, 1u);
        ++posted0;
        while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(base1 + NOC_TARG_ADDR_LO, DG_SYNC_GO_ADDR + 32u);
        PHYS_WR32(base1 + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base1 + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(base1 + NOC_RET_ADDR_LO, DG_SYNC_GO_ADDR + 32u);
        PHYS_WR32(base1 + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base1 + NOC_RET_ADDR_HI, mc1);
        PHYS_WR32(base1 + NOC_PACKET_TAG, 0u);
        PHYS_WR32(base1 + NOC_CTRL, kMcastCtrl);
        PHYS_WR32(base1 + NOC_AT_LEN_BE, 16u);
        PHYS_WR32(base1 + NOC_CMD_CTRL, 1u);
        ++posted1;
    }
    while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
    while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted0) < 0) {}
    while ((int32_t)(PHYS_RD32(kNoc1PostedSent) - posted1) < 0) {}
    FENCE();
}

// Fused 1-barrier gather-sync + Core 0 Dual-NOC mcast (strictly ordered on NOC0+NOC1 VC4!)
[[gnu::noinline]] static void sync_and_mcast_src(uint32_t dst_addr, uint32_t src_addr, uint32_t bytes) {
    const volatile DgCfg &c = cfg_ro();
    const uint32_t ep = ++g_sync_ep;
    auto *go_w = (volatile uint32_t *)DG_SYNC_GO_ADDR;
    go_w[4] = ep;
    FENCE();
    if (c.bank_sub != 0u) {
        noc0_write_posted(c.bank_head_noc0, DG_SYNC_ARR_ADDR + c.bank_sub * 16u, DG_SYNC_GO_ADDR + 16u, 16u);
    } else {
        for (uint32_t s = 1u; s < c.bank_workers; ++s) {
            volatile uint32_t *arr = (volatile uint32_t *)(DG_SYNC_ARR_ADDR + s * 16u);
            while (*arr < ep) { FENCE(); }
        }
        if (c.core_rank != 0u) {
            noc0_write_posted(c.core0_noc0, DG_SYNC_ARR_ADDR + 256u + c.dram_bank * 16u, DG_SYNC_GO_ADDR + 16u, 16u);
        } else {
            for (uint32_t b = 1u; b < 8u; ++b) {
                volatile uint32_t *arr = (volatile uint32_t *)(DG_SYNC_ARR_ADDR + 256u + b * 16u);
                while (*arr < ep) { FENCE(); }
            }
            if (bytes >= 16384u) {
                noc_mcast_dual_ep(dst_addr, src_addr, bytes, ep);
            } else {
                noc0_mcast_all(dst_addr, src_addr, bytes);
                go_w[0] = ep;
                FENCE();
                noc0_mcast_all(DG_SYNC_GO_ADDR, DG_SYNC_GO_ADDR, 16u);
            }
            return;
        }
    }
    if (bytes >= 16384u) {
        while (go_w[0] < ep || go_w[8] < ep) { FENCE(); }
    } else {
        while (go_w[0] < ep) { FENCE(); }
    }
    FENCE();
}

static inline void sync_and_mcast(uint32_t addr, uint32_t bytes) {
    sync_and_mcast_src(addr, addr, bytes);
}

// ---- Tensix Init & Dispatch ----
static inline void ten_cfg(uint32_t reg, uint32_t val) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, val);
}

static void init_tensix() {
    PHYS_WR32(kNoc0 + 0x100u, PHYS_RD32(kNoc0 + 0x100u) | (1u << 16));
    PHYS_WR32(kNoc1 + 0x100u, PHYS_RD32(kNoc1 + 0x100u) & ~(1u << 16));
    PHYS_WR32(kNoc0 + 0x060u, 0xFFFFu);
    PHYS_WR32(kNoc1 + 0x060u, 0xFFFFu);

    ten_cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) ten_cfg(reg, 0u);
    ten_cfg(2u, 0u); ten_cfg(13u, 0u); ten_cfg(15u, 0u);
    ten_cfg(18u, 1u); ten_cfg(20u, 0u); ten_cfg(24u, 0xFFFFu);
    ten_cfg(28u, 0x100u); ten_cfg(50u, 0x100u); ten_cfg(56u, 0x00100000u);
    ten_cfg(59u, 0x100u); ten_cfg(68u, 0u); ten_cfg(84u, 0x00400040u);
    ten_cfg(92u, 0u); ten_cfg(113u, 0x08u);
    ten_cfg(59u, 0x100u); ten_cfg(68u, 0u); ten_cfg(84u, 0x00400040u);
    ten_cfg(92u, 0u); ten_cfg(113u, 8u);

    auto *mb_w = (volatile uint32_t *)DG_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(DgMailbox) / 4u; ++i) mb_w[i] = 0u;

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();
    PHYS_WR32(kNcriscPc, DG_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, DG_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, DG_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, DG_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    ten_cfg(185u, 0x1Eu);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 185u * 4u);
    FENCE();

    volatile DgMailbox &m = mb();
    m.heartbeat[0] = 1u;
    FENCE();
    PHYS_WR32(kSoftReset, sr0 & ~kSubResetBits);
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.heartbeat[r] == 0u) { FENCE(); }
    }
    FENCE();
}

static void setup_mvmul_mt_cfg(uint32_t wfmt) {
    if (wfmt == g_mvmul_cfg_key) return;
    const uint32_t wdf = (wfmt == DG_WFMT_BFP4 || wfmt == DG_WFMT_BFP4_NT)     ? uint32_t(DataFormat::BFP4)
                         : (wfmt == DG_WFMT_BF16_T || wfmt == DG_WFMT_BF16_NT) ? uint32_t(DataFormat::BF16)
                                                                               : uint32_t(DataFormat::BFP8);
    const uint32_t transpose =
        (wfmt == DG_WFMT_BF16_NT || wfmt == DG_WFMT_BFP4_NT || wfmt == DG_WFMT_BFP8_NT) ? 0u : 1u;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    ten_cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wdf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, 0x00000001u);
    ten_cfg(71u, 0u);
    ten_cfg(72u, wdf | (transpose << 8));
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    ten_cfg(112u, (1024u << 16) | 0x10u | bf16);
    ten_cfg(113u, 0x08u);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
    g_mvmul_cfg_key = wfmt;
}

static inline uint32_t wfmt_tile_bytes(uint32_t wfmt) {
    return (wfmt == DG_WFMT_BFP4 || wfmt == DG_WFMT_BFP4_NT) ? 144u
         : (wfmt == DG_WFMT_BF16_T || wfmt == DG_WFMT_BF16_NT) ? 512u : 272u;
}

[[gnu::noinline]] static void run_mvmul_mt_range(uint32_t src_noc0, uint32_t dram_base, uint32_t s0, uint32_t s1,
                                                 uint32_t k_tiles, uint32_t wfmt, uint32_t rg,
                                                 uint32_t x_act_addr = DG_X_ACT_ADDR,
                                                 uint32_t out_l1 = DG_LOCAL_OUT_ADDR,
                                                 uint32_t rg_stride = 0u,
                                                 uint32_t dram_strip_stride = 0u,
                                                 uint32_t epilogue = 0u) {
    if (s1 <= s0) return;
    const uint32_t n_strips = s1 - s0;
    const uint32_t strip_bytes = k_tiles * wfmt_tile_bytes(wfmt);
    const uint32_t d_stride = (dram_strip_stride > 0u) ? dram_strip_stride : strip_bytes;
    const volatile DgCfg &c = cfg_ro();
    volatile DgMailbox &m = mb();
    setup_mvmul_mt_cfg(wfmt);

    const uint32_t stride = (strip_bytes + 4095u) & ~4095u;
    uint32_t ring_slots = DG_W_RING_BYTES / stride;
    if (ring_slots > 8u) ring_slots = 8u;
    if (ring_slots < 4u) ring_slots = 4u;

    m.cmd = DG_WCMD_MVMUL_MT;
    m.vec_mode = epilogue;
    m.num_strips = n_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = rg * 8u;
    m.num_sub = rg;
    m.x_sub_stride = (rg_stride > 0u) ? rg_stride : rg;
    m.w_ring_slots = ring_slots;
    m.w_ring_stride = stride;
    m.out_base_l1 = out_l1;
    m.out_stride = (epilogue == 1u) ? (rg * 256u) : (rg * 512u);
    m.x_act_addr = x_act_addr;
    m.w_base_l1 = DG_W_RING_ADDR;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();

    uint32_t issued = 0u, landed = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t slot_rd_target[8]{};
    const uint32_t max_inflight = (strip_bytes > 32768u) ? 4u : ring_slots;
    const uint32_t vc = c.bank_sub & 3u;
    uint32_t iss_slot = 0u, lnd_slot = 0u;

    while (landed < n_strips) {
        while (issued < n_strips && (issued - landed) < max_inflight &&
               (issued < ring_slots || m.w_free > (issued - ring_slots))) {
            const uint32_t ls = s0 + issued;
            noc0_read_chunked(src_noc0, dram_base + ls * d_stride,
                              DG_W_RING_ADDR + iss_slot * stride, strip_bytes, iss_slot, vc, rd_issued);
            slot_rd_target[iss_slot] = rd_issued;
            if (++iss_slot == ring_slots) iss_slot = 0u;
            ++issued;
        }
        while (landed < issued) {
            if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lnd_slot]) < 0 || !noc_id_idle(kNoc0, lnd_slot)) {
                break;
            }
            ++landed;
            m.w_ready = landed;
            FENCE();
            if (++lnd_slot == ring_slots) lnd_slot = 0u;
        }
    }
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) { FENCE(); }
    }
    FENCE();
}

[[gnu::noinline]] static void run_mvmul_mt_l1(uint32_t w_l1_base, uint32_t n_strips, uint32_t k_tiles,
                                              uint32_t strip_bytes, uint32_t wfmt, uint32_t rg,
                                              uint32_t x_act_addr, uint32_t out_l1) {
    if (n_strips == 0u) return;
    volatile DgMailbox &m = mb();
    setup_mvmul_mt_cfg(wfmt);

    m.cmd = DG_WCMD_MVMUL_MT;
    m.vec_mode = 0u;
    m.num_strips = n_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = rg * 8u;
    m.num_sub = rg;
    m.x_sub_stride = rg;
    m.w_ring_slots = n_strips;
    m.w_ring_stride = strip_bytes;
    m.out_base_l1 = out_l1;
    m.out_stride = rg * 512u;
    m.x_act_addr = x_act_addr;
    m.w_base_l1 = w_l1_base;
    m.w_ready = n_strips;
    m.w_free = 0u;
    m.out_ready = 0u;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) { FENCE(); }
    }
    FENCE();
}

[[gnu::noinline]] static void run_sfpu(uint32_t mode, uint32_t x_l1, uint32_t w_l1, uint32_t out_l1,
                                       uint32_t n_blk, uint32_t n_sub = 1u) {
    volatile DgMailbox &m = mb();
    m.cmd = DG_WCMD_SFPU;
    m.vec_mode = mode;
    m.x_act_addr = x_l1;
    m.w_base_l1 = w_l1;
    m.out_base_l1 = out_l1;
    m.num_strips = n_blk;
    m.num_sub = n_sub;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) { FENCE(); }
    }
    g_mvmul_cfg_key = 0xFFFFFFFFu;
    FENCE();
}

[[gnu::noinline]] static void run_cpu_par(uint32_t mode) {
    volatile DgMailbox &m = mb();
    m.cmd = DG_WCMD_CPU_PAR;
    m.vec_mode = mode;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) { FENCE(); }
    }
    FENCE();
}

static inline void my_bank_range(uint32_t spb, uint32_t &s0, uint32_t &s1) {
    const volatile DgCfg &c = cfg_ro();
    s0 = (spb * c.bank_sub) / c.bank_workers;
    s1 = (spb * (c.bank_sub + 1u)) / c.bank_workers;
}

// =========================================================================
// COMMON BUILDING BLOCKS (120-core parallel across N<=256 tokens)
// =========================================================================

// Sticky Dual-NOC tiled 32B row write helper: writes 176 BF16 tiles of row `lr` in sub-chunk `sc` (3 MMIO regs/tile!)
static inline void write_tiled_row_dual_sticky(uint32_t sc_noc0, uint32_t sc_noc1, uint32_t dst_base,
                                               uint32_t R_sc, uint32_t lr, const uint16_t *xb,
                                               uint32_t stg0_addr, uint32_t stg1_addr,
                                               uint32_t &wr0, uint32_t &wr1, uint32_t &s_cnt, uint32_t vc) {
    constexpr uint32_t kHalfKt = DG_DIM_TILES / 2u; // 88
    const uint32_t b0 = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    const uint32_t b1 = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(b0 + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(b0 + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(b0 + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(b0 + NOC_RET_ADDR_HI, sc_noc0);
    PHYS_WR32(b0 + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(b0 + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(b0 + NOC_AT_LEN_BE, 32u);
    while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(b1 + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(b1 + NOC_TARG_ADDR_HI, g_my_noc1);
    PHYS_WR32(b1 + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(b1 + NOC_RET_ADDR_HI, sc_noc1);
    PHYS_WR32(b1 + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(b1 + NOC_CTRL, 0x02u | 0x10u | 0x80u | (((vc & 3u) | 1u) << 13));
    PHYS_WR32(b1 + NOC_AT_LEN_BE, 32u);

    const uint32_t kt_stride = R_sc * 32u;
    uint32_t d0 = dst_base + lr * 32u;
    uint32_t d1 = dst_base + kHalfKt * kt_stride + lr * 32u;
    for (uint32_t kt = 0u; kt < kHalfKt; ++kt) {
        const uint32_t slot = (s_cnt++) & 15u;
        const uint32_t s0 = slot * 64u + (d0 & 63u);
        const uint32_t s1 = slot * 64u + (d1 & 63u);
        auto *p0 = (uint32_t *)(stg0_addr + s0);
        auto *p1 = (uint32_t *)(stg1_addr + s1);
        const auto *x0 = (const uint32_t *)(xb + kt * 16u);
        const auto *x1 = (const uint32_t *)(xb + (kHalfKt + kt) * 16u);
        p0[0] = x0[0]; p0[1] = x0[1]; p0[2] = x0[2]; p0[3] = x0[3];
        p0[4] = x0[4]; p0[5] = x0[5]; p0[6] = x0[6]; p0[7] = x0[7];
        p1[0] = x1[0]; p1[1] = x1[1]; p1[2] = x1[2]; p1[3] = x1[3];
        p1[4] = x1[4]; p1[5] = x1[5]; p1[6] = x1[6]; p1[7] = x1[7];
        FENCE();
        while ((uint32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 14u) {}
        while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(b0 + NOC_TARG_ADDR_LO, stg0_addr + s0);
        PHYS_WR32(b0 + NOC_RET_ADDR_LO, d0);
        PHYS_WR32(b0 + NOC_CMD_CTRL, 1u);
        ++wr0;
        while ((uint32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 14u) {}
        while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(b1 + NOC_TARG_ADDR_LO, stg1_addr + s1);
        PHYS_WR32(b1 + NOC_RET_ADDR_LO, d1);
        PHYS_WR32(b1 + NOC_CMD_CTRL, 1u);
        ++wr1;
        d0 += kt_stride;
        d1 += kt_stride;
    }
}

// Parallel RMSNorm of [N, 2816] FP32 at src_dram -> tiled BF16 [sc & 3][176 kt][rg*8][16] (4-bank sharded!)
// (or 8-bank sharded row-major BF16 if row_major=true!)
[[gnu::noinline]] static void rmsnorm_to_bf16(uint32_t src_dram, uint32_t dst_dram, uint32_t norm_w_dram,
                                              bool with_scale, float extra_mul, uint32_t N, bool row_major = false,
                                              bool src_sharded8 = true) {
    const volatile DgCfg &c = cfg_ro();
    const uint32_t ch0 = c.dram_ch_noc0[0];
    if (with_scale) {
        if (c.core_rank == 0u) noc0_read_fast(ch0, norm_w_dram, DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u);
        sync_and_mcast_src(DG_AUX_L1_ADDR + 0x0000u, DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u);
    }
    const uint32_t n_sc = (N + 63u) >> 6;
    const uint32_t n_my = (N > c.core_rank) ? ((N - 1u - c.core_rank) / c.num_cores + 1u) : 0u;
    if (n_my > 0u) {
        constexpr uint32_t kXfAll = DG_W_RING_ADDR + 0x10000u; // 3 * 11,264 B = 33,792 B
        constexpr uint32_t kXbAll = DG_W_RING_ADDR + 0x20000u; // 3 *  5,632 B = 16,896 B
        {
            uint32_t rdi = PHYS_RD32(kNoc0RdResp);
            for (uint32_t j = 0u; j < n_my; ++j) {
                const uint32_t r = c.core_rank + j * c.num_cores;
                const uint32_t s_noc0 = src_sharded8 ? c.dram_ch_noc0[r & 7u] : ch0;
                const uint32_t s_off  = src_sharded8 ? ((r >> 3) * DG_DIM * 4u) : (r * DG_DIM * 4u);
                noc0_read_chunked(s_noc0, src_dram + s_off, kXfAll + j * DG_DIM * 4u, DG_DIM * 4u, 8u, 0u, rdi);
            }
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
            while (!noc_id_idle(kNoc0, 8u)) {}
            FENCE();
        }
        {
            volatile DgMailbox &m = mb();
            m.num_strips = 0u; // to_bf16
            m.num_sub = n_my;
            m.k_tiles = with_scale ? 1u : 0u;
            m.x_act_addr = kXfAll;
            m.out_base_l1 = kXbAll;
            m.vec_src0 = DG_AUX_L1_ADDR + 0x0000u;
            m.vec_out = gl_rv::f32_bits(extra_mul);
            run_cpu_par(9u); // 3-row parallel 4-RISC RMSNorm!
        }
        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        if (row_major) {
            for (uint32_t j = 0u; j < n_my; ++j) {
                const uint32_t r = c.core_rank + j * c.num_cores;
                noc1_write_nb(c.dram_ch_noc1[r & 7u], dst_dram + (r >> 3) * DG_DIM * 2u,
                              kXbAll + j * DG_DIM * 2u, DG_DIM * 2u, wr1, c.bank_sub & 3u);
            }
        } else {
            auto *stg0 = (uint16_t *)(DG_W_RING_ADDR + 0x0000u);
            auto *stg1 = (uint16_t *)(DG_W_RING_ADDR + 0x0400u);
            constexpr uint32_t kHalfKt = DG_DIM_TILES / 2u;
            uint32_t s_cnt = 0u;
            for (uint32_t j = 0u; j < n_my; ++j) {
                const uint32_t r = c.core_rank + j * c.num_cores;
                const auto *xb = (const uint16_t *)(kXbAll + j * DG_DIM * 2u);
                const uint32_t sc = r >> 6;
                const uint32_t lr = r & 63u;
                const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
                const uint32_t R_sc = ((M_sc + 7u) >> 3) << 3;
                const uint32_t sc_noc0 = c.dram_ch_noc0[sc & 3u];
                const uint32_t sc_noc1 = c.dram_ch_noc1[sc & 3u];
                for (uint32_t kt = 0u; kt < kHalfKt; ++kt) {
                    const uint32_t kt1 = kHalfKt + kt;
                    const uint32_t d0 = dst_dram + kt  * (R_sc * 32u) + lr * 32u;
                    const uint32_t d1 = dst_dram + kt1 * (R_sc * 32u) + lr * 32u;
                    const uint32_t slot = (s_cnt++) & 15u;
                    const uint32_t s0 = slot * 64u + (d0 & 63u);
                    const uint32_t s1 = slot * 64u + (d1 & 63u);
                    auto *p0 = (uint32_t *)(stg0 + (s0 >> 1));
                    auto *p1 = (uint32_t *)(stg1 + (s1 >> 1));
                    const auto *x0 = (const uint32_t *)(xb + kt * 16u);
                    const auto *x1 = (const uint32_t *)(xb + kt1 * 16u);
                    p0[0] = x0[0]; p0[1] = x0[1]; p0[2] = x0[2]; p0[3] = x0[3];
                    p0[4] = x0[4]; p0[5] = x0[5]; p0[6] = x0[6]; p0[7] = x0[7];
                    p1[0] = x1[0]; p1[1] = x1[1]; p1[2] = x1[2]; p1[3] = x1[3];
                    p1[4] = x1[4]; p1[5] = x1[5]; p1[6] = x1[6]; p1[7] = x1[7];
                    FENCE();
                    noc0_write_nb(sc_noc0, d0, DG_W_RING_ADDR + 0x0000u + s0, 32u, wr0, c.bank_sub & 3u);
                    noc1_write_nb(sc_noc1, d1, DG_W_RING_ADDR + 0x0400u + s1, 32u, wr1, c.bank_sub & 3u);
                }
            }
        }
        noc0_wait_writes(wr0);
        noc1_wait_writes(wr1);
    }
    // Zero any padded rows in last sub-chunk if tiled
    if (!row_major) {
        const uint32_t last_sc = n_sc - 1u;
        const uint32_t M_last = N - last_sc * 64u;
        const uint32_t R_last = ((M_last + 7u) >> 3) * 8u;
        if (M_last < R_last && c.core_rank < (R_last - M_last)) {
            const uint32_t lr = M_last + c.core_rank;
            auto *zb = (uint32_t *)(DG_AUX_L1_ADDR + 0x8000u);
            for (uint32_t i = 0u; i < 16u; ++i) zb[i] = 0u;
            FENCE();
            const uint32_t sc_noc1 = c.dram_ch_noc1[last_sc & 3u];
            uint32_t wr = PHYS_RD32(kNoc1WrAck);
            for (uint32_t kt = 0u; kt < DG_DIM_TILES; ++kt) {
                const uint32_t dst_a = dst_dram + kt * (R_last * 32u) + lr * 32u;
                noc1_write_nb(sc_noc1, dst_a, DG_AUX_L1_ADDR + 0x8000u + (dst_a & 63u), 32u, wr, 0u);
            }
            noc1_wait_writes(wr);
        }
    }
    sync_chip();
}

// Parallel RMSNorm + optional add + optional residual + optional layer_scalar across [N, 2816] FP32 (8-bank sharded!)
[[gnu::noinline]] static void rmsnorm_post_f32(uint32_t in_dram, uint32_t norm_w_dram, bool with_scale,
                                               uint32_t add_dram, uint32_t out_dram, float scale_out, uint32_t N,
                                               bool in_sharded8 = true) {
    const volatile DgCfg &c = cfg_ro();
    const uint32_t ch0 = c.dram_ch_noc0[0];
    if (with_scale) {
        if (c.core_rank == 0u) noc0_read_fast(ch0, norm_w_dram, DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u);
        sync_and_mcast_src(DG_AUX_L1_ADDR + 0x0000u, DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u);
    }
    const uint32_t n_my = (N > c.core_rank) ? ((N - 1u - c.core_rank) / c.num_cores + 1u) : 0u;
    if (n_my > 0u) {
        constexpr uint32_t kXfAll = DG_W_RING_ADDR + 0x10000u; // 3 * 11,264 B
        constexpr uint32_t kAfAll = DG_W_RING_ADDR + 0x20000u; // 3 * 11,264 B
        {
            uint32_t rdi = PHYS_RD32(kNoc0RdResp);
            for (uint32_t j = 0u; j < n_my; ++j) {
                const uint32_t r = c.core_rank + j * c.num_cores;
                const uint32_t r_noc0 = c.dram_ch_noc0[r & 7u];
                const uint32_t r_off8 = (r >> 3) * DG_DIM * 4u;
                const uint32_t in_noc0 = in_sharded8 ? r_noc0 : ch0;
                const uint32_t in_off  = in_sharded8 ? r_off8 : (r * DG_DIM * 4u);
                noc0_read_chunked(in_noc0, in_dram + in_off, kXfAll + j * DG_DIM * 4u, DG_DIM * 4u, 8u, 0u, rdi);
                if (add_dram != 0u) {
                    noc0_read_chunked(r_noc0, add_dram + r_off8, kAfAll + j * DG_DIM * 4u, DG_DIM * 4u, 8u, 0u, rdi);
                }
            }
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
            while (!noc_id_idle(kNoc0, 8u)) {}
            FENCE();
        }
        {
            volatile DgMailbox &m = mb();
            m.num_strips = 1u; // post_f32
            m.num_sub = n_my;
            m.k_tiles = (with_scale ? 1u : 0u) | ((add_dram != 0u) ? 2u : 0u);
            m.x_act_addr = kXfAll;
            m.w_base_l1 = kAfAll;
            m.vec_src0 = DG_AUX_L1_ADDR + 0x0000u;
            m.vec_out = gl_rv::f32_bits(scale_out);
            run_cpu_par(9u); // 3-row parallel 4-RISC RMSNorm!
        }
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t j = 0u; j < n_my; ++j) {
            const uint32_t r = c.core_rank + j * c.num_cores;
            noc1_write_nb(c.dram_ch_noc1[r & 7u], out_dram + (r >> 3) * DG_DIM * 4u,
                          kXfAll + j * DG_DIM * 4u, DG_DIM * 4u, wr1, c.bank_sub & 3u);
        }
        noc1_wait_writes(wr1);
    }
    sync_chip();
}

// Sticky Dual-NOC 64B row flush helper (sets static MMIO once -> 4 regs/row instead of 10!)
static inline void write_64b_sharded8_dual_sticky(uint32_t dst_dram, uint32_t row_stride_b, uint32_t col_off,
                                                  uint32_t r_start, uint32_t M_rows, uint32_t src_base,
                                                  uint32_t &wr0, uint32_t &wr1, uint32_t vc) {
    const volatile DgCfg &c = cfg_ro();
    const uint32_t b0 = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    const uint32_t b1 = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(b0 + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(b0 + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(b0 + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(b0 + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(b0 + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(b0 + NOC_AT_LEN_BE, 64u);
    while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(b1 + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(b1 + NOC_TARG_ADDR_HI, g_my_noc1);
    PHYS_WR32(b1 + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(b1 + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(b1 + NOC_CTRL, 0x02u | 0x10u | 0x80u | (((vc & 3u) | 1u) << 13));
    PHYS_WR32(b1 + NOC_AT_LEN_BE, 64u);
    for (uint32_t lr = 0u; lr < M_rows; ++lr) {
        const uint32_t r = r_start + lr;
        const uint32_t dst_a = dst_dram + (r >> 3) * row_stride_b + col_off;
        const uint32_t src_a = src_base + lr * 64u;
        if ((lr & 1u) == 0u) {
            while ((uint32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 14u) {}
            while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(b0 + NOC_TARG_ADDR_LO, src_a);
            PHYS_WR32(b0 + NOC_RET_ADDR_LO, dst_a);
            PHYS_WR32(b0 + NOC_RET_ADDR_HI, c.dram_ch_noc0[r & 7u]);
            PHYS_WR32(b0 + NOC_CMD_CTRL, 1u);
            ++wr0;
        } else {
            while ((uint32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 14u) {}
            while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(b1 + NOC_TARG_ADDR_LO, src_a);
            PHYS_WR32(b1 + NOC_RET_ADDR_LO, dst_a);
            PHYS_WR32(b1 + NOC_RET_ADDR_HI, c.dram_ch_noc1[r & 7u]);
            PHYS_WR32(b1 + NOC_CMD_CTRL, 1u);
            ++wr1;
        }
    }
}

// Scatter MVMUL_MT strips [n_strips][R_sc][16] FP32 from DG_LOCAL_OUT_ADDR to row-major [N, out_dim] FP32 in DRAM (Dual-NOC!)
[[gnu::noinline]] static void scatter_mt_strips_to_dram(uint32_t dst_dram, uint32_t out_dim, uint32_t sc,
                                                        uint32_t M_sc, uint32_t R_sc, uint32_t s0, uint32_t s1,
                                                        bool sharded8 = true) {
    const volatile DgCfg &c = cfg_ro();
    const uint32_t ch0_r = c.dram_ch_noc0[0];
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    const uint32_t bank = c.dram_bank;
    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
    uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
    for (uint32_t i = 0u; i < (s1 - s0); ++i) {
        const uint32_t g_strip = (s0 + i) * 8u + bank;
        const uint32_t col_off = g_strip * 64u;
        const uint32_t src_base = DG_LOCAL_OUT_ADDR + i * R_sc * 64u;
        if (sharded8) {
            write_64b_sharded8_dual_sticky(dst_dram, out_dim * 4u, col_off, sc * 64u, M_sc, src_base, wr0, wr1, c.bank_sub & 3u);
        } else {
            for (uint32_t lr = 0u; lr < M_sc; ++lr) {
                const uint32_t r = sc * 64u + lr;
                const uint32_t dst_a  = dst_dram + r * out_dim * 4u + col_off;
                if ((lr & 1u) == 0u) {
                    noc0_write_nb(ch0_r, dst_a, src_base + lr * 64u, 64u, wr0, c.bank_sub & 3u);
                } else {
                    noc1_write_nb(ch0_w, dst_a, src_base + lr * 64u, 64u, wr1, c.bank_sub & 3u);
                }
            }
        }
    }
    noc0_wait_writes(wr0);
    noc1_wait_writes(wr1);
}

// Broadcast [k_tiles][R_sc][16] BF16 from bank_id DRAM into DG_X_ACT_ADDR on ALL 120 cores (Dual-NOC!)
[[gnu::noinline]] static void load_and_bcast_x_bf16(uint32_t src_dram, uint32_t bytes, uint32_t bank_id = 0u) {
    const volatile DgCfg &c = cfg_ro();
    if (c.core_rank == 0u) {
        noc0_read_fast(c.dram_ch_noc0[bank_id], src_dram, DG_X_ACT_ADDR, bytes);
    }
    sync_and_mcast_src(DG_X_ACT_ADDR, DG_X_ACT_ADDR, bytes);
}

// =========================================================================
// SELF-CONDITIONING (Decoder input: pre_norm(soft) -> GeGLU -> post_norm(in + sc))
// =========================================================================
[[gnu::noinline]] static void run_self_conditioning(uint32_t N, bool use_sc) {
    const volatile DgCfg &c = cfg_ro();
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t scr = c.scratch_dram_addr;

    if (!use_sc) {
        // Step 0: soft_embeddings = 0 -> post_norm(inputs_embeds + 0) = RMSNorm_noscale(inputs_embeds)!
        rmsnorm_post_f32(scr + DG_DSCR_X_IN, 0u, false, 0u, scr + DG_DSCR_X_RES, 1.0f, N, false);
        return;
    }

    // 1. pre_norm(soft_embeds) -> 4-bank tiled BF16 at DG_DSCR_X_BF16
    rmsnorm_to_bf16(scr + DG_DSCR_SOFT_IN, scr + DG_DSCR_X_BF16, c.sc_norm_dram, true, 1.0f, N, false, false);

    // 2. Paired GeGLU (self_cond.gu -> SFPU GeGLU -> 4-bank DG_DSCR_MLP_H -> self_cond.dn -> 8-bank DG_DSCR_X_TMP)
    const uint32_t n_sc = (N + 63u) >> 6;
    const uint32_t bank = c.dram_bank;
    const uint32_t n_pairs_b = (bank < 4u) ? 17u : 16u;
    for (uint32_t sc = 0u; sc < n_sc; ++sc) {
        const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
        const uint32_t rg = (M_sc + 7u) >> 3;
        const uint32_t R_sc = rg * 8u;
        load_and_bcast_x_bf16(scr + DG_DSCR_X_BF16, DG_DIM_TILES * R_sc * 32u, sc & 3u);

        uint32_t p0 = 0u, p1 = 0u;
        my_bank_range(n_pairs_b, p0, p1);
        const uint32_t np = p1 - p0;
        if (np > 0u) {
            run_mvmul_mt_range(c.dram_noc0, c.sc_gu_dram, p0 * 2u, p1 * 2u, DG_DIM_TILES, DG_WFMT_BFP8, rg,
                               DG_X_ACT_ADDR, DG_AUX_L1_ADDR + 0x0000u, 0u, 0u, 1u); // Fused in-Dest SFPU GeGLU!
            uint32_t wr = PHYS_RD32(kNoc1WrAck);
            const uint32_t sc_noc1 = c.dram_ch_noc1[sc & 3u];
            for (uint32_t i = 0u; i < np; ++i) {
                const uint32_t gp = (p0 + i) * 8u + bank;
                noc1_write_nb(sc_noc1, scr + DG_DSCR_MLP_H + gp * R_sc * 32u,
                              DG_AUX_L1_ADDR + i * R_sc * 32u, R_sc * 32u, wr, c.bank_sub & 3u);
            }
            noc1_wait_writes(wr);
        }
        sync_chip();

        load_and_bcast_x_bf16(scr + DG_DSCR_MLP_H, DG_DENSE_TILES * R_sc * 32u, sc & 3u);
        uint32_t s0 = 0u, s1 = 0u;
        my_bank_range(DG_DIM_SPB, s0, s1);
        run_mvmul_mt_range(c.dram_noc0, c.sc_dn_dram, s0, s1, DG_DENSE_TILES, DG_WFMT_BFP8, rg);
        scatter_mt_strips_to_dram(scr + DG_DSCR_X_TMP, DG_DIM, sc, M_sc, R_sc, s0, s1, true);
        sync_chip();
    }

    // 3. combined = inputs_embeds + sc_signal; out = post_norm(combined) -> 8-bank DG_DSCR_X_RES!
    auto *a = (float *)(DG_AUX_L1_ADDR + 0x0000u);
    auto *b = (float *)(DG_AUX_L1_ADDR + 0x3000u);
    for (uint32_t r = c.core_rank; r < N; r += c.num_cores) {
        noc0_read_fast(ch0, scr + DG_DSCR_X_IN + r * DG_DIM * 4u, DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u);
        noc0_read_fast(c.dram_ch_noc0[r & 7u], scr + DG_DSCR_X_TMP + (r >> 3) * DG_DIM * 4u, DG_AUX_L1_ADDR + 0x3000u, DG_DIM * 4u);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t d = 0u; d < DG_DIM; d += 4u) {
            a[d + 0u] += b[d + 0u]; s0 += a[d + 0u] * a[d + 0u];
            a[d + 1u] += b[d + 1u]; s1 += a[d + 1u] * a[d + 1u];
            a[d + 2u] += b[d + 2u]; s2 += a[d + 2u] * a[d + 2u];
            a[d + 3u] += b[d + 3u]; s3 += a[d + 3u] * a[d + 3u];
        }
        const float ir = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInvDim + kRmsEps);
        for (uint32_t d = 0u; d < DG_DIM; ++d) a[d] *= ir;
        FENCE();
        noc1_write_sync(c.dram_ch_noc1[r & 7u], scr + DG_DSCR_X_RES + (r >> 3) * DG_DIM * 4u, DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u, c.bank_sub & 3u);
    }
    sync_chip();
}

// =========================================================================
// TRANSFORMER LAYER (30 layers: SWA/FA Attention + Dense MLP + Grouped MoE)
// =========================================================================
[[gnu::noinline]] static void run_dg_layer(uint32_t l, uint32_t N, bool is_decoder,
                                           uint32_t start_pos, uint32_t cached_len) {
    const volatile DgCfg &c = cfg_ro();
    const volatile DgLayerDesc &L = layer_ro(l);
    volatile DgCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t n_sc = (N + 63u) >> 6;
    const bool is_fa = (L.is_fa != 0u);
    const uint32_t hd = is_fa ? DG_FA_HDIM : DG_SWA_HDIM;       // 512 or 256
    const uint32_t hd_t = hd >> 4;                              // 32 or 16
    const uint32_t kv_h = is_fa ? DG_FA_KV_HEADS : DG_SWA_KV_HEADS; // 2 or 8
    const uint32_t gqa = DG_Q_HEADS / kv_h;                     // 8 or 2
    const uint32_t q_dim = DG_Q_HEADS * hd;                     // 8192 or 4096
    const uint32_t qkv_dim = is_fa ? (q_dim + kv_h * hd) : (q_dim + 2u * kv_h * hd); // 9216 or 8192
    const uint32_t qkv_spb = (qkv_dim >> 4) >> 3;               // 72 or 64

    // Norms blob offsets (in bytes from L.norms_dram)
    constexpr uint32_t kOffInputLn     = 0u * DG_DIM * 4u;
    constexpr uint32_t kOffPostAttnLn  = 1u * DG_DIM * 4u;
    constexpr uint32_t kOffPreFfLn     = 2u * DG_DIM * 4u;
    constexpr uint32_t kOffPostFfLn1   = 3u * DG_DIM * 4u;
    constexpr uint32_t kOffPreFfLn2    = 4u * DG_DIM * 4u;
    constexpr uint32_t kOffPostFfLn2   = 5u * DG_DIM * 4u;
    constexpr uint32_t kOffPostFfLn    = 6u * DG_DIM * 4u;
    constexpr uint32_t kOffRouterScale = 7u * DG_DIM * 4u;
    constexpr uint32_t kOffQNorm       = 8u * DG_DIM * 4u;
    const uint32_t kOffKNorm           = kOffQNorm + hd * 4u;
    const uint32_t kOffPerExpScale     = kOffKNorm + hd * 4u;

    // ---------------------------------------------------------------------
    // 1. ATTENTION: input_ln -> QKV/QK -> norm+RoPE+KV pack -> FlashAttention -> O_proj -> post_attn_ln + res
    // ---------------------------------------------------------------------
    const uint32_t t0 = wall_clock();
    // Layer 0 computes input_ln; layers 1..29 already computed by previous layer's Mega-Fusion C!
    if (l == 0u) {
        rmsnorm_to_bf16(scr + DG_DSCR_X_RES, scr + DG_DSCR_X_BF16, L.norms_dram + kOffInputLn, true, 1.0f, N, false);
    }

    for (uint32_t sc = 0u; sc < n_sc; ++sc) {
        const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
        const uint32_t rg = (M_sc + 7u) >> 3;
        const uint32_t R_sc = rg * 8u;
        load_and_bcast_x_bf16(scr + DG_DSCR_X_BF16, DG_DIM_TILES * R_sc * 32u, sc & 3u);
        uint32_t s0 = 0u, s1 = 0u;
        my_bank_range(qkv_spb, s0, s1);
        run_mvmul_mt_range(c.dram_noc0, L.qkv_dram, s0, s1, DG_DIM_TILES, L.qkv_fmt, rg);
        scatter_mt_strips_to_dram(scr + DG_DSCR_ATTN_QKV, qkv_dim, sc, M_sc, R_sc, s0, s1, true);
        sync_chip();
    }
    const uint32_t t1 = wall_clock();
    if (rank == 0u) cmd.cyc_attn_qkv += (t1 - t0);

    // 1b. Zero any newly entered KV blocks on tok==0 (encoder) OR partial canvas blocks (decoder)!
    // Skip completely when decoder fills all 64 tokens/block (N multiple of 64) since 1c overwrites 100%!
    if (is_decoder) {
        if ((N & 63u) != 0u && rank < 4u * kv_h) {
            const uint32_t cb = rank / kv_h;
            const uint32_t hk = rank - cb * kv_h;
            const uint32_t hb = is_fa ? DG_FA_HEAD_BYTES : DG_SWA_HEAD_BYTES;
            auto *zb = (uint32_t *)DG_W_RING_ADDR;
            for (uint32_t i = 0u; i < 4096u; ++i) zb[i] = 0u;
            FENCE();
            const uint32_t dst_noc1 = c.dram_ch_noc1[cb & 3u];
            const uint32_t blk_b = scr + DG_DSCR_CANVAS_KV;
            uint32_t wr = PHYS_RD32(kNoc1WrAck);
            for (uint32_t kv_t = 0u; kv_t < 2u; ++kv_t) {
                const uint32_t dst_a = blk_b + (kv_t * kv_h + hk) * hb;
                for (uint32_t off = 0u; off < hb; off += 16384u) {
                    const uint32_t ch = (hb - off > 16384u) ? 16384u : (hb - off);
                    noc1_write_nb(dst_noc1, dst_a + off, DG_W_RING_ADDR, ch, wr, hk & 3u);
                }
            }
            noc1_wait_writes(wr);
        }
    } else {
        if (rank < kv_h) {
            const uint32_t hb = is_fa ? DG_FA_HEAD_BYTES : DG_SWA_HEAD_BYTES;
            auto *pt = (uint16_t *)(DG_AUX_L1_ADDR + 0x1000u);
            bool pt_ld = false;
            auto *zb = (uint32_t *)DG_W_RING_ADDR;
            for (uint32_t i = 0u; i < 4096u; ++i) zb[i] = 0u;
            FENCE();
            for (uint32_t r = 0u; r < N; ++r) {
                const uint32_t pos = start_pos + r;
                if ((pos & 63u) == 0u) {
                    uint32_t dst_noc1 = 0u, blk_b = 0u;
                    if (is_fa) {
                        if (!pt_ld) {
                            noc0_read_fast(ch0, scr + DG_DSCR_PAGE_TABLE, DG_AUX_L1_ADDR + 0x1000u, 8192u);
                            pt_ld = true;
                        }
                        const uint32_t pb = pt[pos >> 6];
                        dst_noc1 = c.dram_ch_noc1[pb & 7u];
                        blk_b = c.fa_kv_base + (pb >> 3) * c.fa_kv_blk_stride + L.kv_layer_off;
                    } else {
                        const uint32_t slot_blk = (pos >> 6) & 15u;
                        dst_noc1 = c.dram_ch_noc1[slot_blk & 7u];
                        blk_b = c.swa_kv_base + (slot_blk >> 3) * (DG_NUM_SWA_LAYERS * DG_SWA_LAYER_BLK_B) + L.kv_layer_off;
                    }
                    uint32_t wr = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t kv_t = 0u; kv_t < 2u; ++kv_t) {
                        const uint32_t dst_a = blk_b + (kv_t * kv_h + rank) * hb;
                        for (uint32_t off = 0u; off < hb; off += 16384u) {
                            const uint32_t ch = (hb - off > 16384u) ? 16384u : (hb - off);
                            noc1_write_nb(dst_noc1, dst_a + off, DG_W_RING_ADDR, ch, wr, rank & 3u);
                        }
                    }
                    noc1_wait_writes(wr);
                }
            }
        }
    }
    sync_chip();

    // 1c. 120-core x 4-RISC parallel K/V Norm + RoPE + BFP8 KV Pack!
    // Decoder fast path (N multiple of 16): shard by (hk, ks_g) = 128 chunks (SWA) / 32 chunks (FA) ->
    // 1 contiguous 4.3KB/8.7KB write for K + 16B/256B coalesced writes for V (31x fewer DRAM writes!).
    {
        auto *pt = (uint16_t *)(DG_AUX_L1_ADDR + 0x1000u);
        constexpr uint32_t kStg = DG_W_RING_ADDR; // 128 KiB staging ring (512 slots x 256 B; free during step 3!)
        if (rank == 0u) noc0_read_fast(ch0, L.norms_dram + kOffKNorm, DG_AUX_L1_ADDR + 0x0000u, hd * 4u);
        sync_and_mcast_src(DG_AUX_L1_ADDR + 0x0000u, DG_AUX_L1_ADDR + 0x0000u, hd * 4u);
        if (is_fa && !is_decoder) noc0_read_fast(ch0, scr + DG_DSCR_PAGE_TABLE, DG_AUX_L1_ADDR + 0x1000u, 8192u);

        const uint32_t hb = is_fa ? DG_FA_HEAD_BYTES : DG_SWA_HEAD_BYTES;
        const uint32_t k_strip_b = hd_t * 272u;
        const uint32_t rope_ang = is_fa ? DG_FA_ROPE_ANGLES : DG_SWA_ROPE_ANGLES;
        const uint32_t rope_dram = scr + (is_fa ? DG_DSCR_ROPE_FA : DG_DSCR_ROPE_SWA);
        const float inv_hd = is_fa ? kInvFaHd : kInvSwaHd;

        constexpr uint32_t kKRaw = DG_W_RING_ADDR + 0x00000u;
        constexpr uint32_t kVRaw = DG_W_RING_ADDR + 0x10000u;
        constexpr uint32_t kRRaw = DG_W_RING_ADDR + 0x20000u;

        if (is_decoder && (N & 7u) == 0u) {
            // 8-row half-chunk sharding: 256 chunks on SWA (max 24 rows vs 32 -> -25% straggler!)
            // and 64 chunks on FA (64 cores active vs 32 -> -50% FA kv_pack!)
            const uint32_t n_hr_tot = N >> 3; // 32 for N=256
            const uint32_t total_chunks = kv_h * n_hr_tot; // 256 (SWA) or 64 (FA)
            for (uint32_t ch_idx = rank; ch_idx < total_chunks; ch_idx += c.num_cores) {
                const uint32_t hr_g = ch_idx / kv_h;
                const uint32_t hk = ch_idx - hr_g * kv_h;
                const uint32_t r0 = hr_g << 3;
                const uint32_t cb = hr_g >> 3;
                const uint32_t ks = (hr_g >> 1) & 3u;
                const uint32_t hr = hr_g & 1u;
                // 1) Batch-read 8 rows of K, V, RoPE in ONE pipelined NOC0 burst!
                {
                    uint32_t rdi = PHYS_RD32(kNoc0RdResp);
                    noc0_read_chunked(ch0, rope_dram + r0 * (rope_ang * 8u), kRRaw, 8u * (rope_ang * 8u), 8u, 0u, rdi);
                    for (uint32_t kr = 0u; kr < 8u; ++kr) {
                        const uint32_t r = r0 + kr;
                        const uint32_t qkv_noc0 = c.dram_ch_noc0[r & 7u];
                        const uint32_t row_off = scr + DG_DSCR_ATTN_QKV + (r >> 3) * qkv_dim * 4u;
                        noc0_read_chunked(qkv_noc0, row_off + (q_dim + hk * hd) * 4u, kKRaw + kr * hd * 4u, hd * 4u, 8u, 0u, rdi);
                        if (!is_fa) {
                            noc0_read_chunked(qkv_noc0, row_off + (q_dim + kv_h * hd + hk * hd) * 4u,
                                              kVRaw + kr * hd * 4u, hd * 4u, 8u, 0u, rdi);
                        }
                    }
                    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
                    while (!noc_id_idle(kNoc0, 8u)) {}
                    FENCE();
                }
                // 2) Run 4-RISC parallel CPU_KV_PACK into 8-row half-chunk coalesced layout!
                const uint32_t ve_align = (ks * 16u + hr * 8u) & 63u;
                {
                    volatile DgMailbox &m = mb();
                    m.x_act_addr = kKRaw;
                    m.w_base_l1 = is_fa ? 0u : kVRaw;
                    m.vec_src0 = DG_AUX_L1_ADDR + 0x0000u;
                    m.w_ring_slots = kRRaw;
                    m.w_ring_stride = ve_align;
                    m.out_base_l1 = DG_X_ACT_ADDR;
                    m.num_sub = 8u;
                    m.num_rows = 2u; // 8-row half-chunk coalesced layout!
                    m.k_tiles = hd_t;
                    m.vec_src1 = rope_ang;
                    m.vec_out = gl_rv::f32_bits(inv_hd);
                    run_cpu_par(8u);
                }
                constexpr uint32_t kKEOut = DG_X_ACT_ADDR + 0x0000u;
                constexpr uint32_t kKDOut = DG_X_ACT_ADDR + 0x2000u;
                constexpr uint32_t kVEOut = DG_X_ACT_ADDR + 0x4000u;
                constexpr uint32_t kVDOut = DG_X_ACT_ADDR + 0x6000u;
                const uint32_t dst_noc0 = c.dram_ch_noc0[cb & 3u];
                const uint32_t dst_noc1 = c.dram_ch_noc1[cb & 3u];
                const uint32_t blk_b = scr + DG_DSCR_CANVAS_KV;
                const uint32_t k_sd = blk_b + hk * hb + ks * k_strip_b;
                const uint32_t v_hd = blk_b + (kv_h + hk) * hb;
                uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                const uint32_t b0 = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
                const uint32_t b1 = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
                const uint32_t vc = c.bank_sub & 3u;
                while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
                PHYS_WR32(b0 + NOC_TARG_ADDR_MID, 0u);
                PHYS_WR32(b0 + NOC_TARG_ADDR_HI, g_my_noc0);
                PHYS_WR32(b0 + NOC_RET_ADDR_MID, 0u);
                PHYS_WR32(b0 + NOC_RET_ADDR_HI, dst_noc0);
                PHYS_WR32(b0 + NOC_PACKET_TAG, 14u << 10);
                PHYS_WR32(b0 + NOC_CTRL, 0x02u | 0x10u | 0x80u | (vc << 13));
                while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
                PHYS_WR32(b1 + NOC_TARG_ADDR_MID, 0u);
                PHYS_WR32(b1 + NOC_TARG_ADDR_HI, g_my_noc1);
                PHYS_WR32(b1 + NOC_RET_ADDR_MID, 0u);
                PHYS_WR32(b1 + NOC_RET_ADDR_HI, dst_noc1);
                PHYS_WR32(b1 + NOC_PACKET_TAG, 14u << 10);
                PHYS_WR32(b1 + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc | 1u) << 13));
                for (uint32_t ds = 0u; ds < hd_t; ++ds) {
                    const uint32_t ke_align = ((ds & 3u) * 16u) + (hr * 8u);
                    while ((uint32_t)(wr0 - PHYS_RD32(kNoc0WrAck)) >= 13u) {}
                    while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
                    PHYS_WR32(b0 + NOC_TARG_ADDR_LO, kKEOut + ds * 64u + ke_align);
                    PHYS_WR32(b0 + NOC_RET_ADDR_LO, k_sd + ds * 16u + hr * 8u);
                    PHYS_WR32(b0 + NOC_AT_LEN_BE, 8u);
                    PHYS_WR32(b0 + NOC_CMD_CTRL, 1u);
                    ++wr0;
                    while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
                    PHYS_WR32(b0 + NOC_TARG_ADDR_LO, kKDOut + ds * 128u);
                    PHYS_WR32(b0 + NOC_RET_ADDR_LO, k_sd + hd_t * 16u + ds * 256u + hr * 128u);
                    PHYS_WR32(b0 + NOC_AT_LEN_BE, 128u);
                    PHYS_WR32(b0 + NOC_CMD_CTRL, 1u);
                    ++wr0;
                    while ((uint32_t)(wr1 - PHYS_RD32(kNoc1WrAck)) >= 13u) {}
                    while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
                    PHYS_WR32(b1 + NOC_TARG_ADDR_LO, kVEOut + ds * 64u + ve_align);
                    PHYS_WR32(b1 + NOC_RET_ADDR_LO, v_hd + ds * 1088u + ks * 16u + hr * 8u);
                    PHYS_WR32(b1 + NOC_AT_LEN_BE, 8u);
                    PHYS_WR32(b1 + NOC_CMD_CTRL, 1u);
                    ++wr1;
                    while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
                    PHYS_WR32(b1 + NOC_TARG_ADDR_LO, kVDOut + ds * 128u);
                    PHYS_WR32(b1 + NOC_RET_ADDR_LO, v_hd + ds * 1088u + 64u + ks * 256u + hr * 128u);
                    PHYS_WR32(b1 + NOC_AT_LEN_BE, 128u);
                    PHYS_WR32(b1 + NOC_CMD_CTRL, 1u);
                    ++wr1;
                }
                noc0_wait_writes(wr0);
                noc1_wait_writes(wr1);
            }
        } else {
        const uint32_t total_kv = kv_h * N;
        const uint32_t n_my = (total_kv > rank) ? ((total_kv - 1u - rank) / c.num_cores + 1u) : 0u;
        if (n_my > 0u) {
            // 1) Batch-read all n_my rows of K, V, RoPE in ONE pipelined NOC0 burst!
            {
                uint32_t rdi = PHYS_RD32(kNoc0RdResp);
                for (uint32_t j = 0u; j < n_my; ++j) {
                    const uint32_t idx = rank + j * c.num_cores;
                    const uint32_t r = idx / kv_h;
                    const uint32_t hk = idx - r * kv_h;
                    const uint32_t qkv_noc0 = c.dram_ch_noc0[r & 7u];
                    const uint32_t row_off = scr + DG_DSCR_ATTN_QKV + (r >> 3) * qkv_dim * 4u;
                    noc0_read_chunked(qkv_noc0, row_off + (q_dim + hk * hd) * 4u, kKRaw + j * hd * 4u, hd * 4u, 8u, 0u, rdi);
                    if (!is_fa) {
                        noc0_read_chunked(qkv_noc0, row_off + (q_dim + kv_h * hd + hk * hd) * 4u,
                                          kVRaw + j * hd * 4u, hd * 4u, 8u, 0u, rdi);
                    }
                    noc0_read_chunked(ch0, rope_dram + r * (rope_ang * 8u), kRRaw + j * (rope_ang * 8u),
                                      rope_ang * 8u, 8u, 0u, rdi);
                }
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
                while (!noc_id_idle(kNoc0, 8u)) {}
                FENCE();
            }
            // 2) Run 4-RISC parallel K/V norm + RoPE + BFP8 pack into DG_X_ACT_ADDR!
            {
                volatile DgMailbox &m = mb();
                m.x_act_addr = kKRaw;
                m.w_base_l1 = is_fa ? 0u : kVRaw;
                m.vec_src0 = DG_AUX_L1_ADDR + 0x0000u;
                m.w_ring_slots = kRRaw;
                m.out_base_l1 = DG_X_ACT_ADDR;
                m.num_sub = n_my;
                m.num_rows = 0u; // per-token encoder layout
                m.k_tiles = hd_t;
                m.vec_src1 = rope_ang;
                m.vec_out = gl_rv::f32_bits(inv_hd);
                run_cpu_par(8u); // 4-RISC CPU_KV_PACK!
            }
            // 3) Stream all packed BFP8 K (NOC0) and V (NOC1) writes in ONE dual-NOC pipelined burst!
            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            uint32_t s_cnt = 0u;
            for (uint32_t j = 0u; j < n_my; ++j) {
                const uint32_t idx = rank + j * c.num_cores;
                const uint32_t r = idx / kv_h;
                const uint32_t hk = idx - r * kv_h;
                uint32_t dst_noc0 = 0u, dst_noc1 = 0u, blk_b = 0u, tok = 0u;
                if (is_decoder) {
                    const uint32_t cb = r >> 6;
                    tok = r & 63u;
                    dst_noc0 = c.dram_ch_noc0[cb & 3u];
                    dst_noc1 = c.dram_ch_noc1[cb & 3u];
                    blk_b = scr + DG_DSCR_CANVAS_KV;
                } else {
                    const uint32_t pos = start_pos + r;
                    tok = pos & 63u;
                    if (is_fa) {
                        const uint32_t pb = pt[pos >> 6];
                        dst_noc0 = c.dram_ch_noc0[pb & 7u];
                        dst_noc1 = c.dram_ch_noc1[pb & 7u];
                        blk_b = c.fa_kv_base + (pb >> 3) * c.fa_kv_blk_stride + L.kv_layer_off;
                    } else {
                        const uint32_t slot_blk = (pos >> 6) & 15u;
                        dst_noc0 = c.dram_ch_noc0[slot_blk & 7u];
                        dst_noc1 = c.dram_ch_noc1[slot_blk & 7u];
                        blk_b = c.swa_kv_base + (slot_blk >> 3) * (DG_NUM_SWA_LAYERS * DG_SWA_LAYER_BLK_B) + L.kv_layer_off;
                    }
                }
                const uint32_t ks = tok >> 4;
                const uint32_t kr = tok & 15u;
                const uint32_t k_sd = blk_b + hk * hb + ks * k_strip_b;
                const uint32_t v_hd = blk_b + (kv_h + hk) * hb;
                for (uint32_t ds = 0u; ds < hd_t; ++ds) {
                    const auto *ob = (const uint8_t *)(DG_X_ACT_ADDR + (j * hd_t + ds) * 64u);
                    const uint32_t ke_dst = k_sd + ds * 16u + kr;
                    const uint32_t kd_dst = k_sd + hd_t * 16u + ds * 256u + kr * 16u;
                    const uint32_t ve_dst = v_hd + ds * 1088u + tok;
                    const uint32_t vd_dst = v_hd + ds * 1088u + 64u + tok * 16u;
                    const uint32_t s_idx = (s_cnt++) & 511u;
                    const uint32_t ke_src = kStg + s_idx * 256u + 0u   + (ke_dst & 63u);
                    const uint32_t kd_src = kStg + s_idx * 256u + 64u  + (kd_dst & 63u);
                    const uint32_t ve_src = kStg + s_idx * 256u + 128u + (ve_dst & 63u);
                    const uint32_t vd_src = kStg + s_idx * 256u + 192u + (vd_dst & 63u);
                    *(uint8_t *)ke_src = ob[0];
                    *(uint8_t *)ve_src = ob[32];
                    const auto *ks32 = (const uint32_t *)(ob + 16u);
                    const auto *vs32 = (const uint32_t *)(ob + 48u);
                    auto *kd32 = (uint32_t *)kd_src;
                    auto *vd32 = (uint32_t *)vd_src;
                    kd32[0] = ks32[0]; kd32[1] = ks32[1]; kd32[2] = ks32[2]; kd32[3] = ks32[3];
                    vd32[0] = vs32[0]; vd32[1] = vs32[1]; vd32[2] = vs32[2]; vd32[3] = vs32[3];
                    FENCE();
                    noc0_write_nb(dst_noc0, ke_dst, ke_src, 1u, wr0, c.bank_sub & 3u);
                    noc0_write_nb(dst_noc0, kd_dst, kd_src, 16u, wr0, c.bank_sub & 3u);
                    noc1_write_nb(dst_noc1, ve_dst, ve_src, 1u, wr1, c.bank_sub & 3u);
                    noc1_write_nb(dst_noc1, vd_dst, vd_src, 16u, wr1, c.bank_sub & 3u);
                }
            }
            noc0_wait_writes(wr0);
            noc1_wait_writes(wr1);
        }
        }
    }
    sync_chip();
    const uint32_t t1c = wall_clock();
    if (rank == 0u) cmd.cyc_sub[0] += (t1c - t1);

    // 1d. 112-core parallel FlashAttention (decoder N==256: 7 chunks of [40,40,40,40,32,32,32] x 16 Q heads = 112/120 cores!)
    // Cuts critical-path rows per core from 64 -> 40 (-37.5%) with zero stragglers!
    const bool use_7chunk = is_decoder && (N == 256u);
    const uint32_t n_fa_chunks = use_7chunk ? 7u : n_sc;
    if (rank < DG_Q_HEADS * n_fa_chunks) {
        const uint32_t ci = rank >> 4;
        const uint32_t qh = rank & 15u;
        const uint32_t hk = qh / gqa;
        const uint32_t r_start = use_7chunk ? ((ci < 4u) ? (ci * 40u) : (160u + (ci - 4u) * 32u)) : (ci * 64u);
        const uint32_t M_sc = use_7chunk ? ((ci < 4u) ? 40u : 32u) : (((ci + 1u) * 64u <= N) ? 64u : (N - ci * 64u));
        const uint32_t rg = (M_sc + 7u) >> 3;
        const uint32_t R_sc = rg * 8u;
        const uint32_t pos_sc = start_pos + r_start;
        const uint32_t hb = is_fa ? DG_FA_HEAD_BYTES : DG_SWA_HEAD_BYTES;
        const uint32_t k_strip_b = hd_t * 272u;
        const uint32_t rope_ang = is_fa ? DG_FA_ROPE_ANGLES : DG_SWA_ROPE_ANGLES;
        const uint32_t rope_dram = scr + (is_fa ? DG_DSCR_ROPE_FA : DG_DSCR_ROPE_SWA);
        const float inv_hd = is_fa ? kInvFaHd : kInvSwaHd;

        // Prep Q[M_sc][hd] -> pipelined 8-bank read + 4-RISC CPU_FA_QPREP -> tiled BF16 at DG_X_ACT_ADDR!
        noc0_read_fast(ch0, L.norms_dram + kOffQNorm, DG_AUX_L1_ADDR + 0x0000u, hd * 4u);
        auto *pt = (uint16_t *)(DG_AUX_L1_ADDR + 0x3000u);
        if (is_fa) noc0_read_fast(ch0, scr + DG_DSCR_PAGE_TABLE, DG_AUX_L1_ADDR + 0x3000u, 8192u);
        {
            uint32_t rdi = PHYS_RD32(kNoc0RdResp);
            // Batch all M_sc rows of Q (across 8 banks!) + contiguous M_sc rows of RoPE in ONE pipelined NOC0 burst!
            noc0_read_chunked(ch0, rope_dram + r_start * (rope_ang * 8u),
                              DG_W_RING_ADDR + 0x20000u, M_sc * (rope_ang * 8u), 8u, 0u, rdi);
            for (uint32_t lr = 0u; lr < M_sc; ++lr) {
                const uint32_t r = r_start + lr;
                noc0_read_chunked(c.dram_ch_noc0[r & 7u], scr + DG_DSCR_ATTN_QKV + (r >> 3) * qkv_dim * 4u + qh * hd * 4u,
                                  DG_W_RING_ADDR + lr * hd * 4u, hd * 4u, 8u, 0u, rdi);
            }
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
            while (!noc_id_idle(kNoc0, 8u)) {}
            FENCE();
        }
        {
            volatile DgMailbox &m = mb();
            m.x_act_addr = DG_W_RING_ADDR;
            m.w_base_l1 = DG_W_RING_ADDR + 0x20000u;
            m.vec_src0 = DG_AUX_L1_ADDR + 0x0000u;
            m.out_base_l1 = DG_X_ACT_ADDR;
            m.num_sub = M_sc;
            m.num_rows = R_sc;
            m.k_tiles = hd_t;
            m.vec_src1 = rope_ang;
            m.vec_out = gl_rv::f32_bits(inv_hd);
            run_cpu_par(6u); // 4-RISC CPU_FA_QPREP!
        }

        // Buffers in DG_X_ACT_ADDR + 0x10000:
        //   P:      DG_X_ACT_ADDR + 0x10000 (8 KiB: [4 ks][R_sc][16] BF16)
        //   O_acc:  DG_X_ACT_ADDR + 0x14000 (128 KiB: [hd_t][R_sc][16] FP32)
        //   State:  DG_AUX_L1_ADDR + 0x5000 (12 KiB: m_bc +0, l_bc +0x1000, a_bc +0x2000)
        //   KV L1:  Double-buffered in DG_W_RING_ADDR:
        //           Slot 0: K +0x00000, V +0x10000
        //           Slot 1: K +0x20000, V +0x30000
        //           Jobs:   +0x40000
        constexpr uint32_t kFaP     = DG_X_ACT_ADDR + 0x10000u;
        constexpr uint32_t kFaOAcc  = DG_X_ACT_ADDR + 0x14000u;
        constexpr uint32_t kFaState = DG_AUX_L1_ADDR + 0x5000u;
        const uint32_t kKvK[2] = {DG_W_RING_ADDR + 0x00000u, DG_W_RING_ADDR + 0x20000u};
        const uint32_t kKvV[2] = {DG_W_RING_ADDR + 0x10000u, DG_W_RING_ADDR + 0x30000u};

        {
            volatile DgMailbox &m = mb();
            m.out_base_l1 = kFaOAcc;
            m.num_strips = hd_t * R_sc * 16u;
            run_cpu_par(0u); // CPU_ZERO_U32
        }
        auto *m_bc = (float *)(kFaState + 0x0000u);
        auto *l_bc = (float *)(kFaState + 0x1000u);
        for (uint32_t i = 0u; i < R_sc * 16u; ++i) { m_bc[i] = -1e30f; l_bc[i] = 0.0f; }
        FENCE();

        struct KvJob {
            uint32_t src_noc0;
            uint32_t blk_b;
            uint32_t blk_start;
            uint16_t blk_nt;
            uint16_t is_causal;
        };
        auto *jobs = (KvJob *)(DG_W_RING_ADDR + 0x40000u);
        uint32_t n_jobs = 0u;

        if (is_decoder) {
            const uint32_t enc_start_tok = (!is_fa && cached_len > DG_SWA_WIN) ? (cached_len - DG_SWA_WIN) : 0u;
            const uint32_t lb_start = enc_start_tok >> 6;
            const uint32_t lb_end = (cached_len + 63u) >> 6;
            for (uint32_t lb = lb_start; lb < lb_end; ++lb) {
                const uint32_t b_start = lb << 6;
                const uint32_t b_nt = (b_start + 64u <= cached_len) ? 64u : (cached_len - b_start);
                uint32_t src_noc0 = 0u, blk_b = 0u;
                if (is_fa) {
                    const uint32_t pb = pt[lb];
                    src_noc0 = c.dram_ch_noc0[pb & 7u];
                    blk_b = c.fa_kv_base + (pb >> 3) * c.fa_kv_blk_stride + L.kv_layer_off;
                } else {
                    const uint32_t slot_blk = lb & 15u;
                    src_noc0 = c.dram_ch_noc0[slot_blk & 7u];
                    blk_b = c.swa_kv_base + (slot_blk >> 3) * (DG_NUM_SWA_LAYERS * DG_SWA_LAYER_BLK_B) + L.kv_layer_off;
                }
                jobs[n_jobs++] = {src_noc0, blk_b, b_start, uint16_t(b_nt), 0u};
            }
            for (uint32_t cb = 0u; cb < n_sc; ++cb) {
                const uint32_t b_nt = ((cb + 1u) * 64u <= N) ? 64u : (N - cb * 64u);
                jobs[n_jobs++] = {c.dram_ch_noc0[cb & 3u], scr + DG_DSCR_CANVAS_KV, start_pos + cb * 64u, uint16_t(b_nt), 0u};
            }
        } else {
            const uint32_t end_tok = pos_sc + M_sc;
            const uint32_t min_tok = (!is_fa && pos_sc >= DG_SWA_WIN) ? (pos_sc + 1u - DG_SWA_WIN) : 0u;
            const uint32_t lb_start = min_tok >> 6;
            const uint32_t lb_end = (end_tok + 63u) >> 6;
            for (uint32_t lb = lb_start; lb < lb_end; ++lb) {
                const uint32_t b_start = lb << 6;
                const uint32_t b_nt = (b_start + 64u <= end_tok) ? 64u : (end_tok - b_start);
                uint32_t src_noc0 = 0u, blk_b = 0u;
                if (is_fa) {
                    const uint32_t pb = pt[lb];
                    src_noc0 = c.dram_ch_noc0[pb & 7u];
                    blk_b = c.fa_kv_base + (pb >> 3) * c.fa_kv_blk_stride + L.kv_layer_off;
                } else {
                    const uint32_t slot_blk = lb & 15u;
                    src_noc0 = c.dram_ch_noc0[slot_blk & 7u];
                    blk_b = c.swa_kv_base + (slot_blk >> 3) * (DG_NUM_SWA_LAYERS * DG_SWA_LAYER_BLK_B) + L.kv_layer_off;
                }
                jobs[n_jobs++] = {src_noc0, blk_b, b_start, uint16_t(b_nt), uint16_t((b_start + 64u > pos_sc) ? 1u : 0u)};
            }
        }

        // Double-buffered KV prefetch: overlap jobs[ji+1] DRAM read with jobs[ji] Q@K^T + Softmax + P@V + OACC!
        uint32_t rdi = PHYS_RD32(kNoc0RdResp);
        uint32_t slot_rd[2] = {rdi, rdi};
        auto issue_kv = [&](uint32_t ji, uint32_t slot) {
            const KvJob &jb = jobs[ji];
            const uint32_t n_ks = (jb.blk_nt + 15u) >> 4;
            const uint32_t tag = 8u + slot;
            noc0_read_chunked(jb.src_noc0, jb.blk_b + hk * hb, kKvK[slot], n_ks * k_strip_b, tag, 0u, rdi);
            noc0_read_chunked(jb.src_noc0, jb.blk_b + (kv_h + hk) * hb, kKvV[slot], hb, tag, 0u, rdi);
            slot_rd[slot] = rdi;
        };
        if (n_jobs > 0u) issue_kv(0u, 0u);
        for (uint32_t ji = 0u; ji < n_jobs; ++ji) {
            const uint32_t cur = ji & 1u;
            const uint32_t nxt = cur ^ 1u;
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd[cur]) < 0) {}
            while (!noc_id_idle(kNoc0, 8u + cur)) {}
            FENCE();
            if (ji + 1u < n_jobs) issue_kv(ji + 1u, nxt);

            const KvJob &jb = jobs[ji];
            const uint32_t blk_nt = jb.blk_nt;
            const uint32_t n_ks = (blk_nt + 15u) >> 4;
            const bool is_causal_blk = (jb.is_causal != 0u);

            run_mvmul_mt_l1(kKvK[cur], n_ks, hd_t, k_strip_b, DG_WFMT_BFP8, rg, DG_X_ACT_ADDR, DG_LOCAL_OUT_ADDR);

            const bool full_interior =
                (blk_nt == 64u) && (M_sc == R_sc) &&
                (is_decoder || ((!is_causal_blk) &&
                 (is_fa || (pos_sc + 1u >= DG_SWA_WIN ? (jb.blk_start >= pos_sc + 1u - DG_SWA_WIN) : true))));
            if (full_interior) {
                run_sfpu(0u, DG_LOCAL_OUT_ADDR, kFaState, kFaP, R_sc); // 32-wide HW SFPU FA_SOFTMAX (scale=1.0!)
            } else if (is_decoder && M_sc == R_sc) {
                // Partial decoder enc block (blk_nt < 64): mask cols [blk_nt..63] to -1e30f on 4 RISCs -> 32-wide HW SFPU!
                volatile DgMailbox &m = mb();
                m.x_act_addr = DG_LOCAL_OUT_ADDR;
                m.num_rows = R_sc;
                m.vec_out = blk_nt;
                run_cpu_par(10u);
                run_sfpu(0u, DG_LOCAL_OUT_ADDR, kFaState, kFaP, R_sc);
            } else {
                volatile DgMailbox &m = mb();
                m.x_act_addr = DG_LOCAL_OUT_ADDR;
                m.out_base_l1 = kFaP;
                m.vec_src0 = kFaState;
                m.num_strips = n_ks;
                m.num_sub = M_sc;
                m.num_rows = R_sc;
                m.w_ring_slots = pos_sc;
                m.w_ring_stride = jb.blk_start;
                m.k_tiles = (is_fa || is_decoder) ? 0u : DG_SWA_WIN;
                m.vec_src1 = is_causal_blk ? 1u : 0u;
                m.vec_out = blk_nt;
                run_cpu_par(2u); // CPU_FA_SOFTMAX_CAUSAL
            }

            run_mvmul_mt_l1(kKvV[cur], hd_t, 4u, 1088u, DG_WFMT_BFP8_NT, rg, kFaP, DG_LOCAL_OUT_ADDR);
            if (M_sc == R_sc) {
                run_sfpu(1u, DG_LOCAL_OUT_ADDR, kFaState + 0x2000u, kFaOAcc, R_sc >> 2, hd_t); // 32-wide HW SFPU FA_OACC!
            } else {
                volatile DgMailbox &m = mb();
                m.x_act_addr = DG_LOCAL_OUT_ADDR;
                m.out_base_l1 = kFaOAcc;
                m.vec_src0 = kFaState;
                m.num_strips = hd_t;
                m.num_sub = M_sc;
                m.num_rows = R_sc;
                run_cpu_par(3u); // CPU_FA_OACC_PARTIAL
            }
        }

        // 4-RISC CPU_FA_ONORM: Normalize o_acc by inv_l -> pack BF16 tiles [hd_t][R_sc][16] to DG_W_RING_ADDR!
        {
            volatile DgMailbox &m = mb();
            m.x_act_addr = kFaOAcc;
            m.vec_src0 = kFaState + 0x1000u;
            m.out_base_l1 = DG_W_RING_ADDR;
            m.k_tiles = hd_t;
            m.num_sub = M_sc;
            m.num_rows = R_sc;
            run_cpu_par(7u); // 4-RISC CPU_FA_ONORM!
        }
        if (!use_7chunk) {
            noc1_write_sync(c.dram_ch_noc1[ci & 3u], scr + DG_DSCR_ATTN_OUT + (qh * hd_t) * R_sc * 32u,
                            DG_W_RING_ADDR, hd_t * R_sc * 32u, c.bank_sub & 3u);
        } else {
            // Write [hd_t][M_sc][16] BF16 into 4-bank [sc & 3][q_dim/16][64][16] ATTN_OUT (256B-aligned slices!)
            const uint32_t sc0 = r_start >> 6;
            const uint32_t lr0 = r_start & 63u;
            const uint32_t n0 = (64u - lr0 < M_sc) ? (64u - lr0) : M_sc;
            const uint32_t n1 = M_sc - n0;
            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            for (uint32_t ds = 0u; ds < hd_t; ++ds) {
                const uint32_t src_ds = DG_W_RING_ADDR + ds * M_sc * 32u;
                const uint32_t dst_ds = scr + DG_DSCR_ATTN_OUT + (qh * hd_t + ds) * (64u * 32u);
                noc0_write_nb(c.dram_ch_noc0[sc0 & 3u], dst_ds + lr0 * 32u, src_ds, n0 * 32u, wr0, c.bank_sub & 3u);
                if (n1 > 0u) {
                    noc1_write_nb(c.dram_ch_noc1[(sc0 + 1u) & 3u], dst_ds, src_ds + n0 * 32u, n1 * 32u, wr1, c.bank_sub & 3u);
                }
            }
            noc0_wait_writes(wr0);
            noc1_wait_writes(wr1);
        }
    }
    sync_chip();
    const uint32_t t2 = wall_clock();
    if (rank == 0u) { cmd.cyc_attn_fa += (t2 - t1); cmd.cyc_sub[1] += (t2 - t1c); }

    // 1e. O_proj (22 spb, k_tiles = 256 SWA or 512 FA) -> K-chunked 128 tiles at full rg=8 (4-bank ATTN_OUT -> 8-bank X_TMP!)
    for (uint32_t sc = 0u; sc < n_sc; ++sc) {
        const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
        const uint32_t rg = (M_sc + 7u) >> 3;
        const uint32_t R_sc = rg * 8u;
        const uint32_t kt_o = q_dim >> 4; // 256 or 512
        uint32_t s0 = 0u, s1 = 0u;
        my_bank_range(DG_DIM_SPB, s0, s1);
        const uint32_t ns = s1 - s0;
        if (kt_o * R_sc * 32u <= 384u * 1024u) {
            load_and_bcast_x_bf16(scr + DG_DSCR_ATTN_OUT, kt_o * R_sc * 32u, sc & 3u);
            run_mvmul_mt_range(c.dram_noc0, L.o_dram, s0, s1, kt_o, L.o_fmt, rg);
            scatter_mt_strips_to_dram(scr + DG_DSCR_X_TMP, DG_DIM, sc, M_sc, R_sc, s0, s1, true);
            sync_chip();
        } else {
            // 128-tile K-chunks (2 for SWA, 4 for FA): 128 * 64 * 32 B = 256 KiB <= 384 KiB!
            const uint32_t o_tb = wfmt_tile_bytes(L.o_fmt);
            const uint32_t full_strip_b = kt_o * o_tb;
            const uint32_t n_floats = ns * R_sc * 16u;
            for (uint32_t kc = 0u; kc < kt_o; kc += 128u) {
                load_and_bcast_x_bf16(scr + DG_DSCR_ATTN_OUT + kc * R_sc * 32u, 128u * R_sc * 32u, sc & 3u);
                run_mvmul_mt_range(c.dram_noc0, L.o_dram + kc * o_tb, s0, s1, 128u, L.o_fmt, rg,
                                   DG_X_ACT_ADDR, DG_LOCAL_OUT_ADDR, 0u, full_strip_b);
                volatile DgMailbox &m = mb();
                m.out_base_l1 = DG_AUX_L1_ADDR + 0x6000u;
                m.x_act_addr = DG_LOCAL_OUT_ADDR;
                m.num_rows = n_floats;
                m.num_sub = (kc == 0u) ? 1u : 2u; // 4-RISC copy / add!
                run_cpu_par(12u);
            }
            FENCE();
            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < ns; ++i) {
                const uint32_t g_strip = (s0 + i) * 8u + bank;
                const uint32_t src_b = DG_AUX_L1_ADDR + 0x6000u + i * R_sc * 64u;
                write_64b_sharded8_dual_sticky(scr + DG_DSCR_X_TMP, DG_DIM * 4u, g_strip * 64u,
                                               sc * 64u, M_sc, src_b, wr0, wr1, c.bank_sub & 3u);
            }
            noc0_wait_writes(wr0);
            noc1_wait_writes(wr1);
            sync_chip();
        }
    }
    // Mega-Fusion A: post_attn_ln + res_add + pre_ff_ln (X_BF16) + router_scale (ATTN_OUT) + pre_ff_ln2 (MOE_X) in ONE pass!
    {
        if (rank == 0u) {
            noc0_read_fast(ch0, L.norms_dram + kOffPostAttnLn,  DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u);
            noc0_read_fast(ch0, L.norms_dram + kOffPreFfLn,     DG_AUX_L1_ADDR + 0x3000u, DG_DIM * 4u);
            noc0_read_fast(ch0, L.norms_dram + kOffRouterScale, DG_AUX_L1_ADDR + 0x6000u, DG_DIM * 4u);
            noc0_read_fast(ch0, L.norms_dram + kOffPreFfLn2,    DG_AUX_L1_ADDR + 0x9000u, DG_DIM * 4u);
        }
        sync_and_mcast_src(DG_AUX_L1_ADDR, DG_AUX_L1_ADDR, 0xBC00u);
        const uint32_t n_my = (N > rank) ? ((N - 1u - rank) / c.num_cores + 1u) : 0u;
        if (n_my > 0u) {
            constexpr uint32_t kTmpAll = DG_W_RING_ADDR + 0x10000u;
            constexpr uint32_t kResAll = DG_W_RING_ADDR + 0x20000u;
            constexpr uint32_t kFf1All = DG_W_RING_ADDR + 0x30000u;
            constexpr uint32_t kRtrAll = DG_W_RING_ADDR + 0x38000u;
            constexpr uint32_t kMoeAll = DG_W_RING_ADDR + 0x40000u;
            {
                uint32_t rdi = PHYS_RD32(kNoc0RdResp);
                for (uint32_t j = 0u; j < n_my; ++j) {
                    const uint32_t r = rank + j * c.num_cores;
                    const uint32_t r_noc0 = c.dram_ch_noc0[r & 7u];
                    const uint32_t r_off8 = (r >> 3) * DG_DIM * 4u;
                    noc0_read_chunked(r_noc0, scr + DG_DSCR_X_TMP + r_off8, kTmpAll + j * DG_DIM * 4u, DG_DIM * 4u, 8u, 0u, rdi);
                    noc0_read_chunked(r_noc0, scr + DG_DSCR_X_RES + r_off8, kResAll + j * DG_DIM * 4u, DG_DIM * 4u, 8u, 0u, rdi);
                }
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
                while (!noc_id_idle(kNoc0, 8u)) {}
                FENCE();
            }
            {
                volatile DgMailbox &m = mb();
                m.num_strips = 4u; // Mega-Fusion A!
                m.num_sub = n_my;
                m.x_act_addr = kTmpAll;
                m.w_base_l1 = kResAll;
                m.out_base_l1 = kFf1All;
                m.w_ring_slots = kRtrAll;
                m.w_ring_stride = kMoeAll;
                m.vec_src0 = DG_AUX_L1_ADDR;
                m.vec_out = gl_rv::f32_bits(kInvSqrtDim);
                run_cpu_par(9u);
            }
            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            uint32_t s_cnt = 0u;
            for (uint32_t j = 0u; j < n_my; ++j) {
                const uint32_t r = rank + j * c.num_cores;
                noc0_write_nb(c.dram_ch_noc0[r & 7u], scr + DG_DSCR_X_RES + (r >> 3) * DG_DIM * 4u,
                              kResAll + j * DG_DIM * 4u, DG_DIM * 4u, wr0, c.bank_sub & 3u);
                noc1_write_nb(c.dram_ch_noc1[r & 7u], scr + DG_DSCR_MOE_X + (r >> 3) * DG_DIM * 2u,
                              kMoeAll + j * DG_DIM * 2u, DG_DIM * 2u, wr1, c.bank_sub & 3u);
                const uint32_t sc = r >> 6;
                const uint32_t lr = r & 63u;
                const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
                const uint32_t R_sc = ((M_sc + 7u) >> 3) << 3;
                const uint32_t sc_noc0 = c.dram_ch_noc0[sc & 3u];
                const uint32_t sc_noc1 = c.dram_ch_noc1[sc & 3u];
                write_tiled_row_dual_sticky(sc_noc0, sc_noc1, scr + DG_DSCR_X_BF16, R_sc, lr,
                                            (const uint16_t *)(kFf1All + j * DG_DIM * 2u),
                                            DG_W_RING_ADDR + 0x0000u, DG_W_RING_ADDR + 0x0400u,
                                            wr0, wr1, s_cnt, c.bank_sub & 3u);
                write_tiled_row_dual_sticky(sc_noc0, sc_noc1, scr + DG_DSCR_ATTN_OUT, R_sc, lr,
                                            (const uint16_t *)(kRtrAll + j * DG_DIM * 2u),
                                            DG_W_RING_ADDR + 0x0000u, DG_W_RING_ADDR + 0x0400u,
                                            wr0, wr1, s_cnt, c.bank_sub & 3u);
            }
            noc0_wait_writes(wr0);
            noc1_wait_writes(wr1);
        }
        const uint32_t last_sc = n_sc - 1u;
        const uint32_t M_last = N - last_sc * 64u;
        const uint32_t R_last = ((M_last + 7u) >> 3) * 8u;
        if (M_last < R_last && rank < (R_last - M_last)) {
            const uint32_t lr = M_last + rank;
            auto *zb = (uint32_t *)(DG_W_RING_ADDR + 0x0000u);
            for (uint32_t i = 0u; i < 16u; ++i) zb[i] = 0u;
            FENCE();
            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            const uint32_t sc_noc0 = c.dram_ch_noc0[last_sc & 3u];
            const uint32_t sc_noc1 = c.dram_ch_noc1[last_sc & 3u];
            for (uint32_t kt = 0u; kt < DG_DIM_TILES; ++kt) {
                const uint32_t d0 = scr + DG_DSCR_X_BF16   + kt * (R_last * 32u) + lr * 32u;
                const uint32_t d1 = scr + DG_DSCR_ATTN_OUT + kt * (R_last * 32u) + lr * 32u;
                noc0_write_nb(sc_noc0, d0, DG_W_RING_ADDR + (d0 & 63u), 32u, wr0, c.bank_sub & 3u);
                noc1_write_nb(sc_noc1, d1, DG_W_RING_ADDR + (d1 & 63u), 32u, wr1, c.bank_sub & 3u);
            }
            noc0_wait_writes(wr0);
            noc1_wait_writes(wr1);
        }
        sync_chip();
    }
    const uint32_t t3 = wall_clock();
    if (rank == 0u) cmd.cyc_attn_o += (t3 - t2);

    // ---------------------------------------------------------------------
    // 2. DENSE MLP BRANCH: X_BF16 already computed by Mega-Fusion A -> mlp_gu -> mlp_dn -> raw X_TMP!
    // (post_ff_ln1 folded into Mega-Fusion B+C in 3c!)
    // ---------------------------------------------------------------------
    const uint32_t n_pairs_d = (bank < 4u) ? 17u : 16u;
    for (uint32_t sc = 0u; sc < n_sc; ++sc) {
        const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
        const uint32_t rg = (M_sc + 7u) >> 3;
        const uint32_t R_sc = rg * 8u;
        load_and_bcast_x_bf16(scr + DG_DSCR_X_BF16, DG_DIM_TILES * R_sc * 32u, sc & 3u);

        uint32_t p0 = 0u, p1 = 0u;
        my_bank_range(n_pairs_d, p0, p1);
        const uint32_t np = p1 - p0;
        if (np > 0u) {
            run_mvmul_mt_range(c.dram_noc0, L.mlp_gu_dram, p0 * 2u, p1 * 2u, DG_DIM_TILES, L.mlp_fmt, rg,
                               DG_X_ACT_ADDR, DG_AUX_L1_ADDR + 0x0000u, 0u, 0u, 1u); // Fused in-Dest SFPU GeGLU!
            uint32_t wr = PHYS_RD32(kNoc1WrAck);
            const uint32_t sc_noc1 = c.dram_ch_noc1[sc & 3u];
            for (uint32_t i = 0u; i < np; ++i) {
                const uint32_t gp = (p0 + i) * 8u + bank;
                noc1_write_nb(sc_noc1, scr + DG_DSCR_MLP_H + gp * R_sc * 32u,
                              DG_AUX_L1_ADDR + i * R_sc * 32u, R_sc * 32u, wr, c.bank_sub & 3u);
            }
            noc1_wait_writes(wr);
        }
        sync_chip();

        load_and_bcast_x_bf16(scr + DG_DSCR_MLP_H, DG_DENSE_TILES * R_sc * 32u, sc & 3u);
        uint32_t s0 = 0u, s1 = 0u;
        my_bank_range(DG_DIM_SPB, s0, s1);
        run_mvmul_mt_range(c.dram_noc0, L.mlp_dn_dram, s0, s1, DG_DENSE_TILES, L.mlp_fmt, rg);
        scatter_mt_strips_to_dram(scr + DG_DSCR_X_TMP, DG_DIM, sc, M_sc, R_sc, s0, s1, true);
        sync_chip();
    }
    // post_ff_ln1 is folded into Mega-Fusion B+C in 3c!
    const uint32_t t4 = wall_clock();
    if (rank == 0u) cmd.cyc_mlp += (t4 - t3);

    // ---------------------------------------------------------------------
    // 3. MOE ROUTER + GROUPED 128-EXPERT BFP4 EXECUTION
    // ---------------------------------------------------------------------
    // 3a. Router input (ATTN_OUT) and MoE input (MOE_X) were ALREADY computed by Mega-Fusion A!
    if (c.bank_sub == 0u) {
        for (uint32_t si = 0u; si < n_sc; ++si) {
            const uint32_t sc = (n_sc == 4u) ? ((bank + si) & 3u) : si;
            const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
            const uint32_t rg = (M_sc + 7u) >> 3;
            const uint32_t R_sc = rg * 8u;
            noc0_read_fast(c.dram_ch_noc0[sc & 3u], scr + DG_DSCR_ATTN_OUT, DG_X_ACT_ADDR, DG_DIM_TILES * R_sc * 32u);
            run_mvmul_mt_range(c.dram_noc0, L.router_dram, 0u, 1u, DG_DIM_TILES, DG_WFMT_BFP8, rg);
            scatter_mt_strips_to_dram(scr + DG_DSCR_MOE_IDX, DG_NUM_EXPERTS, sc, M_sc, R_sc, 0u, 1u, true);
        }
    }
    sync_chip();

    // 120-core parallel softmax -> top-8 -> normalize -> * per_expert_scale -> direct L1 gather to Core 0 -> mcast MoeGrpTable!
    struct MoeGrpTable {
        uint16_t cnt[DG_NUM_EXPERTS];
        uint16_t off[DG_NUM_EXPERTS];
        uint16_t tok[DG_MAX_N * DG_TOP_K];
        float    w[DG_MAX_N * DG_TOP_K];
    };
    struct alignas(64) TokTop8 {
        uint16_t eid[DG_TOP_K];
        float    w[DG_TOP_K];
        uint32_t pad[4];
    };
    static_assert(sizeof(TokTop8) == 64, "TokTop8 must be 64B");
    {
        auto *pes = (float *)(DG_AUX_L1_ADDR + 0x0000u);    // 512 B
        auto *sc_row = (float *)(DG_AUX_L1_ADDR + 0x0400u); // 512 B
        auto *t8_out = (TokTop8 *)(DG_AUX_L1_ADDR + 0x0800u); // 64 B
        if (rank == 0u) noc0_read_fast(ch0, L.norms_dram + kOffPerExpScale, DG_AUX_L1_ADDR + 0x0000u, DG_NUM_EXPERTS * 4u);
        sync_and_mcast_src(DG_AUX_L1_ADDR + 0x0000u, DG_AUX_L1_ADDR + 0x0000u, DG_NUM_EXPERTS * 4u);
        uint32_t wr = PHYS_RD32(kNoc1WrAck);
        for (uint32_t r = rank; r < N; r += c.num_cores) {
            noc0_read_fast(c.dram_ch_noc0[r & 7u], scr + DG_DSCR_MOE_IDX + (r >> 3) * DG_NUM_EXPERTS * 4u,
                           DG_AUX_L1_ADDR + 0x0400u, DG_NUM_EXPERTS * 4u);
            float mx = sc_row[0];
            for (uint32_t e = 1u; e < DG_NUM_EXPERTS; ++e) if (sc_row[e] > mx) mx = sc_row[e];
            float se = 0.0f;
            for (uint32_t e = 0u; e < DG_NUM_EXPERTS; ++e) {
                sc_row[e] = gl_rv::fast_expf(sc_row[e] - mx);
                se += sc_row[e];
            }
            const float inv_se = gl_rv::fast_rcp(se);
            for (uint32_t e = 0u; e < DG_NUM_EXPERTS; ++e) sc_row[e] *= inv_se;

            uint16_t best_id[DG_TOP_K];
            float best_v[DG_TOP_K];
            for (uint32_t k = 0u; k < DG_TOP_K; ++k) { best_id[k] = 0u; best_v[k] = -1.0f; }
            for (uint32_t e = 0u; e < DG_NUM_EXPERTS; ++e) {
                const float v = sc_row[e];
                if (v > best_v[DG_TOP_K - 1u]) {
                    uint32_t p = DG_TOP_K - 1u;
                    while (p > 0u && v > best_v[p - 1u]) {
                        best_v[p] = best_v[p - 1u]; best_id[p] = best_id[p - 1u]; --p;
                    }
                    best_v[p] = v; best_id[p] = uint16_t(e);
                }
            }
            float wsum = 0.0f;
            for (uint32_t k = 0u; k < DG_TOP_K; ++k) wsum += best_v[k];
            const float inv_w = (wsum > 0.0f) ? gl_rv::fast_rcp(wsum) : 0.0f;
            TokTop8 *dst_t8 = (rank == 0u) ? ((TokTop8 *)(DG_W_RING_ADDR + 0x4000u) + r) : t8_out;
            for (uint32_t k = 0u; k < DG_TOP_K; ++k) {
                const uint16_t eid = best_id[k];
                dst_t8->eid[k] = eid;
                dst_t8->w[k] = best_v[k] * inv_w * pes[eid];
            }
            if (rank != 0u) {
                FENCE();
                noc1_write_nb(c.core0_noc1, DG_W_RING_ADDR + 0x4000u + r * 64u,
                              DG_AUX_L1_ADDR + 0x0800u, 64u, wr, c.bank_sub & 3u);
                noc1_wait_writes(wr);
            }
        }
        sync_chip();
        if (rank == 0u) {
            const auto *all_t8 = (const TokTop8 *)(DG_W_RING_ADDR + 0x4000u);
            auto *grp = (MoeGrpTable *)(DG_AUX_L1_ADDR + 0x2000u);
            for (uint32_t e = 0u; e < DG_NUM_EXPERTS; ++e) grp->cnt[e] = 0u;
            for (uint32_t r = 0u; r < N; ++r) {
                for (uint32_t k = 0u; k < DG_TOP_K; ++k) grp->cnt[all_t8[r].eid[k]]++;
            }
            uint16_t cur = 0u;
            for (uint32_t e = 0u; e < DG_NUM_EXPERTS; ++e) {
                grp->off[e] = cur;
                cur += grp->cnt[e];
                grp->cnt[e] = 0u;
            }
            for (uint32_t r = 0u; r < N; ++r) {
                for (uint32_t k = 0u; k < DG_TOP_K; ++k) {
                    const uint16_t eid = all_t8[r].eid[k];
                    const uint32_t dst = grp->off[eid] + grp->cnt[eid]++;
                    grp->tok[dst] = uint16_t(r);
                    grp->w[dst] = all_t8[r].w[k];
                }
            }
            FENCE();
            noc0_mcast_all(DG_AUX_L1_ADDR + 0x2000u, DG_AUX_L1_ADDR + 0x2000u, sizeof(MoeGrpTable));
        }
        sync_chip();
    }
    // DG_DSCR_MOE_X was already computed in the fused 3a RMSNorm pass!
    const uint32_t t5 = wall_clock();
    if (rank == 0u) cmd.cyc_moe_rtr += (t5 - t4);

    // 3b. Grouped Expert Execution across all 120 cores! (MoeGrpTable already in DG_AUX_L1_ADDR + 0x2000!)
    const auto *grp = (const MoeGrpTable *)(DG_AUX_L1_ADDR + 0x2000u);
    const uint32_t n_pairs_m = (bank < 4u) ? 6u : 5u; // 44 pairs across 8 banks
    const uint32_t exp_gu_stride = n_pairs_m * 2u * (DG_DIM_TILES * 144u);
    const uint32_t exp_dn_stride = DG_DIM_SPB * (DG_MOE_TILES * 144u);

    uint32_t dn_s0 = 0u, dn_s1 = 0u;
    my_bank_range(DG_DIM_SPB, dn_s0, dn_s1);
    const uint32_t dn_ns = dn_s1 - dn_s0; // 1 or 2 on 120 cores!
    // Rotated range for e1 in 2-expert pairs: (bank_sub + 1) % bank_workers -> max 3 strips/core instead of 4 (25% faster exp_dn!)
    const uint32_t rot_sub = (c.bank_sub + 1u < c.bank_workers) ? (c.bank_sub + 1u) : 0u;
    const uint32_t dn1_s0 = (DG_DIM_SPB * rot_sub) / c.bank_workers;
    const uint32_t dn1_s1 = (DG_DIM_SPB * (rot_sub + 1u)) / c.bank_workers;
    const uint32_t dn1_ns = dn1_s1 - dn1_s0;
    // L1 accumulators: moe_acc0 in DG_AUX_L1_ADDR + 0x6000 (<= 32 KiB), moe_acc1 in DG_W_RING_ADDR + 0x70000 (<= 32 KiB)!
    auto *moe_acc_l1  = (float *)(DG_AUX_L1_ADDR + 0x6000u);
    auto *moe_acc1_l1 = (float *)(DG_W_RING_ADDR + 0x70000u);
    {
        volatile DgMailbox &m = mb();
        m.out_base_l1 = DG_AUX_L1_ADDR + 0x6000u;
        m.num_rows = dn_ns * N * 16u;
        m.num_sub = 0u;
        run_cpu_par(12u);
        m.out_base_l1 = DG_W_RING_ADDR + 0x70000u;
        m.num_rows = dn1_ns * N * 16u;
        m.num_sub = 0u;
        run_cpu_par(12u);
    }

    // FFD Bin-Packing + 2-Head Parallel Gather (Core 0 on NOC0 + Core 1 on NOC1, unified sticky NOC loopback!)
    // + 2-Head Batched Parallel Mcast (1 sender per physical NOC = zero VC4 conflict, single PostedSent wait!)
    struct ExpJob { uint16_t eid; uint16_t off; uint8_t B; uint8_t R; };
    constexpr uint32_t kGathBuf  = DG_W_RING_ADDR + 0x10000u; // 180,224 B (88 kt * 64 * 32B -> 0x10000..0x3C000, free during exp_dn!)
    constexpr uint32_t kHStage   = DG_W_RING_ADDR + 0x5A000u; // 90,112 B (0x5A000..0x70000, exact fit for 44*64*32!)
    constexpr uint32_t kJobsAddr = DG_W_RING_ADDR + 0x88000u; // 32 KiB free at top of W_RING
    auto *ejobs_raw = (ExpJob *)kJobsAddr;
    auto *ejobs     = (ExpJob *)(kJobsAddr + 0x1000u);
    uint32_t n_ejobs = 0u;
    for (uint32_t eid = 0u; eid < DG_NUM_EXPERTS; ++eid) {
        const uint32_t cnt = grp->cnt[eid];
        if (cnt == 0u) continue;
        const uint32_t base_off = grp->off[eid];
        for (uint32_t b0 = 0u; b0 < cnt; b0 += 64u) {
            const uint32_t B_e = (cnt - b0 > 64u) ? 64u : (cnt - b0);
            const uint32_t R_e = ((B_e + 7u) >> 3) << 3;
            ejobs_raw[n_ejobs++] = {uint16_t(eid), uint16_t(base_off + b0), uint8_t(B_e), uint8_t(R_e)};
        }
    }
    // Counting sort descending by R (R in {8,16,24,32,40,48,56,64}) for optimal FFD bin-packing!
    {
        uint32_t bc[9]{};
        for (uint32_t i = 0u; i < n_ejobs; ++i) bc[ejobs_raw[i].R >> 3]++;
        uint32_t pos[9]{};
        uint32_t cur = 0u;
        for (int b = 8; b >= 1; --b) { pos[b] = cur; cur += bc[b]; }
        for (uint32_t i = 0u; i < n_ejobs; ++i) ejobs[pos[ejobs_raw[i].R >> 3]++] = ejobs_raw[i];
    }
    auto *used = (uint8_t *)(kJobsAddr + 0x2000u);
    for (uint32_t i = 0u; i < n_ejobs; ++i) used[i] = 0u;

    constexpr uint32_t kKtHalf = DG_DIM_TILES / 2u; // 88 tiles per head (Core 0: 0..87 in DG_X_ACT_ADDR, Core 1: 88..175 in kGathBuf!)
    const uint32_t c0_coord = c.all_coords[0];
    const uint32_t c1_coord = c.all_coords[1];
    auto gather_real_row_2head = [&](uint32_t x_ek_base, uint32_t gath_ek_off, uint32_t lr, uint32_t R_e, uint32_t tok_id) {
        noc0_read_fast(c.dram_ch_noc0[tok_id & 7u], scr + DG_DSCR_MOE_X + (tok_id >> 3) * DG_DIM * 2u,
                       DG_W_RING_ADDR, DG_DIM * 2u);
        // Unified sticky NOC0 + NOC1 fast-path for ALL cores (including Core 0 & Core 1 via local NOC loopback — zero CPU copy!)
        const uint32_t b0 = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
        const uint32_t b1 = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
        while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(b0 + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(b0 + NOC_TARG_ADDR_HI, g_my_noc0);
        PHYS_WR32(b0 + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(b0 + NOC_RET_ADDR_HI, c0_coord);
        PHYS_WR32(b0 + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(b0 + NOC_CTRL, 0x02u | 0x80u);
        PHYS_WR32(b0 + NOC_AT_LEN_BE, 32u);
        while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(b1 + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(b1 + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(b1 + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(b1 + NOC_RET_ADDR_HI, c1_coord);
        PHYS_WR32(b1 + NOC_PACKET_TAG, 14u << 10);
        PHYS_WR32(b1 + NOC_CTRL, 0x02u | 0x80u | (1u << 13));
        PHYS_WR32(b1 + NOC_AT_LEN_BE, 32u);
        uint32_t dst0 = x_ek_base + lr * 32u;
        uint32_t dst1 = kGathBuf + gath_ek_off + lr * 32u;
        const uint32_t d_step = R_e * 32u;
        uint32_t src0 = DG_W_RING_ADDR;
        uint32_t src1 = DG_W_RING_ADDR + kKtHalf * 32u;
        for (uint32_t k = 0u; k < kKtHalf - 1u; ++k) {
            while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(b0 + NOC_TARG_ADDR_LO, src0);
            PHYS_WR32(b0 + NOC_RET_ADDR_LO, dst0);
            PHYS_WR32(b0 + NOC_CMD_CTRL, 1u);
            while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(b1 + NOC_TARG_ADDR_LO, src1);
            PHYS_WR32(b1 + NOC_RET_ADDR_LO, dst1);
            PHYS_WR32(b1 + NOC_CMD_CTRL, 1u);
            src0 += 32u; src1 += 32u; dst0 += d_step; dst1 += d_step;
        }
        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        while (PHYS_RD32(b0 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(b0 + NOC_CTRL, 0x02u | 0x10u | 0x80u);
        PHYS_WR32(b0 + NOC_TARG_ADDR_LO, src0);
        PHYS_WR32(b0 + NOC_RET_ADDR_LO, dst0);
        PHYS_WR32(b0 + NOC_CMD_CTRL, 1u);
        ++wr0;
        while (PHYS_RD32(b1 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(b1 + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
        PHYS_WR32(b1 + NOC_TARG_ADDR_LO, src1);
        PHYS_WR32(b1 + NOC_RET_ADDR_LO, dst1);
        PHYS_WR32(b1 + NOC_CMD_CTRL, 1u);
        ++wr1;
        noc0_wait_writes(wr0);
        noc1_wait_writes(wr1);
    };

    auto run_exp_dn_acc = [&](const ExpJob &jb, uint32_t h_l1_addr, uint32_t s0_d, uint32_t s1_d, float *acc_l1) {
        const uint32_t rg = jb.R >> 3;
        const uint32_t ns_d = s1_d - s0_d;
        run_mvmul_mt_range(c.dram_noc0, L.exp_dn_dram + jb.eid * exp_dn_stride,
                           s0_d, s1_d, DG_MOE_TILES, DG_WFMT_BFP4, rg, h_l1_addr);
        if (ns_d * jb.B >= 4u) {
            volatile DgMailbox &m = mb();
            m.x_act_addr = DG_LOCAL_OUT_ADDR;
            m.out_base_l1 = (uint32_t)(uintptr_t)acc_l1;
            m.w_base_l1 = DG_AUX_L1_ADDR + 0x2000u;
            m.num_strips = ns_d;
            m.num_rows = jb.R;
            m.num_sub = jb.B;
            m.k_tiles = jb.off;
            m.vec_out = N;
            run_cpu_par(11u);
        } else {
            for (uint32_t i = 0u; i < ns_d; ++i) {
                const float *out_f = (const float *)(DG_LOCAL_OUT_ADDR + i * jb.R * 64u);
                float *acc_s = acc_l1 + i * N * 16u;
                for (uint32_t lr = 0u; lr < jb.B; ++lr) {
                    const uint32_t tok_id = grp->tok[jb.off + lr];
                    const float w = grp->w[jb.off + lr];
                    const float *src = out_f + lr * 16u;
                    float *dst = acc_s + tok_id * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        dst[k + 0u] += src[k + 0u] * w;
                        dst[k + 1u] += src[k + 1u] * w;
                        dst[k + 2u] += src[k + 2u] * w;
                        dst[k + 3u] += src[k + 3u] * w;
                    }
                }
            }
        }
    };

    uint32_t n_done = 0u;
    uint32_t scan_start = 0u;
    while (n_done < n_ejobs) {
        // First-Fit Decreasing bin-packing: pack up to 8 experts with sum(R_k) <= 64!
        uint32_t K = 0u, R_tot = 0u, B_tot = 0u;
        ExpJob cur_j[8];
        uint32_t x_off[8], g_off[8], h_off[8], b_off[8];
        while (scan_start < n_ejobs && used[scan_start]) ++scan_start;
        for (uint32_t i = scan_start; i < n_ejobs && K < 8u; ++i) {
            if (used[i]) continue;
            if (R_tot + ejobs[i].R <= 64u) {
                used[i] = 1u;
                cur_j[K] = ejobs[i];
                x_off[K] = DG_X_ACT_ADDR + DG_DIM_TILES * R_tot * 32u;
                g_off[K] = kKtHalf * R_tot * 32u;
                h_off[K] = DG_MOE_TILES * R_tot * 32u;
                b_off[K] = B_tot;
                R_tot += ejobs[i].R;
                B_tot += ejobs[i].B;
                ++K;
                ++n_done;
                if (R_tot == 64u) break;
            }
        }

        const uint32_t te0 = wall_clock();
        // 1) 2-Head Parallel Gather (Core 0 on NOC0 -> DG_X_ACT_ADDR, Core 1 on NOC1 -> kGathBuf, unified sticky loopback!)
        if (rank < B_tot) {
            uint32_t ek = 0u;
            while (ek + 1u < K && rank >= b_off[ek + 1u]) ++ek;
            const uint32_t lr = rank - b_off[ek];
            const ExpJob &jb = cur_j[ek];
            gather_real_row_2head(x_off[ek], g_off[ek], lr, jb.R, grp->tok[jb.off + lr]);
        }
        // Fused 1-barrier Arrival + 2-Head Batched Parallel Mcast (Core 0 on NOC0 VC4, Core 1 on NOC1 VC4 simultaneously!)
        const uint32_t ep_m = ++g_sync_ep;
        auto *go_w = (volatile uint32_t *)DG_SYNC_GO_ADDR;
        auto *go_b = (volatile uint32_t *)(DG_SYNC_GO_ADDR + 64u); // +64: c0 done, +80: c1 done, +96: c1 start
        go_w[4] = ep_m;
        FENCE();
        if (c.bank_sub != 0u) {
            noc0_write_posted(c.bank_head_noc0, DG_SYNC_ARR_ADDR + c.bank_sub * 16u, DG_SYNC_GO_ADDR + 16u, 16u);
        } else {
            for (uint32_t s = 1u; s < c.bank_workers; ++s) {
                volatile uint32_t *arr = (volatile uint32_t *)(DG_SYNC_ARR_ADDR + s * 16u);
                while (*arr < ep_m) { FENCE(); }
            }
            if (rank != 0u) {
                noc0_write_posted(c.core0_noc0, DG_SYNC_ARR_ADDR + 256u + bank * 16u, DG_SYNC_GO_ADDR + 16u, 16u);
                if (rank == 1u) {
                    // Wait for Core 0's 16B kick -> launch ALL K slices + sentinel on NOC1 with ONE PostedSent wait + overlapped NOC0 self-DMA!
                    while (go_b[8] < ep_m) { FENCE(); }
                    const uint32_t base1 = kNoc1 + 3u * NOC_CMD_BUF_OFFSET;
                    constexpr uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u;
                    uint32_t posted1 = PHYS_RD32(kNoc1PostedSent);
                    uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
                    for (uint32_t ek = 0u; ek < K; ++ek) {
                        const uint32_t slice_b = kKtHalf * cur_j[ek].R * 32u;
                        const uint32_t dst_a = x_off[ek] + slice_b;
                        const uint32_t src_a = kGathBuf + g_off[ek];
                        for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
                            const uint32_t mc = c.rects[ri][0] | (c.rects[ri][1] << 6) | (c.rects[ri][2] << 12) | (c.rects[ri][3] << 18);
                            for (uint32_t off = 0u; off < slice_b; off += 16384u) {
                                const uint32_t ch = (slice_b - off > 16384u) ? 16384u : (slice_b - off);
                                while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
                                PHYS_WR32(base1 + NOC_TARG_ADDR_LO, src_a + off);
                                PHYS_WR32(base1 + NOC_TARG_ADDR_MID, 0u);
                                PHYS_WR32(base1 + NOC_TARG_ADDR_HI, g_my_noc1);
                                PHYS_WR32(base1 + NOC_RET_ADDR_LO, dst_a + off);
                                PHYS_WR32(base1 + NOC_RET_ADDR_MID, 0u);
                                PHYS_WR32(base1 + NOC_RET_ADDR_HI, mc);
                                PHYS_WR32(base1 + NOC_PACKET_TAG, 0u);
                                PHYS_WR32(base1 + NOC_CTRL, kMcastCtrl);
                                PHYS_WR32(base1 + NOC_AT_LEN_BE, ch);
                                PHYS_WR32(base1 + NOC_CMD_CTRL, 1u);
                                ++posted1;
                            }
                        }
                        noc0_write_nb(g_my_noc0, dst_a, src_a, slice_b, wr0, 0u);
                    }
                    const uint32_t sent_addr = DG_SYNC_GO_ADDR + 80u;
                    go_b[4] = ep_m;
                    FENCE();
                    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
                        const uint32_t mc = c.rects[ri][0] | (c.rects[ri][1] << 6) | (c.rects[ri][2] << 12) | (c.rects[ri][3] << 18);
                        while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
                        PHYS_WR32(base1 + NOC_TARG_ADDR_LO, sent_addr);
                        PHYS_WR32(base1 + NOC_TARG_ADDR_MID, 0u);
                        PHYS_WR32(base1 + NOC_TARG_ADDR_HI, g_my_noc1);
                        PHYS_WR32(base1 + NOC_RET_ADDR_LO, sent_addr);
                        PHYS_WR32(base1 + NOC_RET_ADDR_MID, 0u);
                        PHYS_WR32(base1 + NOC_RET_ADDR_HI, mc);
                        PHYS_WR32(base1 + NOC_PACKET_TAG, 0u);
                        PHYS_WR32(base1 + NOC_CTRL, kMcastCtrl);
                        PHYS_WR32(base1 + NOC_AT_LEN_BE, 16u);
                        PHYS_WR32(base1 + NOC_CMD_CTRL, 1u);
                        ++posted1;
                    }
                    while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
                    while ((int32_t)(PHYS_RD32(kNoc1PostedSent) - posted1) < 0) {}
                    noc0_wait_writes(wr0);
                }
            } else {
                for (uint32_t b = 1u; b < 8u; ++b) {
                    volatile uint32_t *arr = (volatile uint32_t *)(DG_SYNC_ARR_ADDR + 256u + b * 16u);
                    while (*arr < ep_m) { FENCE(); }
                }
                // Kick Core 1 immediately (~60 ns), then launch ALL K slices + sentinel on NOC0 with ONE PostedSent wait!
                go_b[8] = ep_m;
                FENCE();
                noc0_write_posted(c1_coord, DG_SYNC_GO_ADDR + 96u, DG_SYNC_GO_ADDR + 96u, 16u);
                const uint32_t base0 = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
                constexpr uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u;
                uint32_t posted0 = PHYS_RD32(kNoc0PostedSent);
                for (uint32_t ek = 0u; ek < K; ++ek) {
                    const uint32_t slice_b = kKtHalf * cur_j[ek].R * 32u;
                    const uint32_t a = x_off[ek];
                    for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
                        const uint32_t mc = c.rects[ri][2] | (c.rects[ri][3] << 6) | (c.rects[ri][0] << 12) | (c.rects[ri][1] << 18);
                        for (uint32_t off = 0u; off < slice_b; off += 16384u) {
                            const uint32_t ch = (slice_b - off > 16384u) ? 16384u : (slice_b - off);
                            while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
                            PHYS_WR32(base0 + NOC_TARG_ADDR_LO, a + off);
                            PHYS_WR32(base0 + NOC_TARG_ADDR_MID, 0u);
                            PHYS_WR32(base0 + NOC_TARG_ADDR_HI, g_my_noc0);
                            PHYS_WR32(base0 + NOC_RET_ADDR_LO, a + off);
                            PHYS_WR32(base0 + NOC_RET_ADDR_MID, 0u);
                            PHYS_WR32(base0 + NOC_RET_ADDR_HI, mc);
                            PHYS_WR32(base0 + NOC_PACKET_TAG, 0u);
                            PHYS_WR32(base0 + NOC_CTRL, kMcastCtrl);
                            PHYS_WR32(base0 + NOC_AT_LEN_BE, ch);
                            PHYS_WR32(base0 + NOC_CMD_CTRL, 1u);
                            ++posted0;
                        }
                    }
                }
                const uint32_t sent_addr = DG_SYNC_GO_ADDR + 64u;
                go_b[0] = ep_m;
                FENCE();
                for (uint32_t ri = 0u; ri < c.num_rects; ++ri) {
                    const uint32_t mc = c.rects[ri][2] | (c.rects[ri][3] << 6) | (c.rects[ri][0] << 12) | (c.rects[ri][1] << 18);
                    while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
                    PHYS_WR32(base0 + NOC_TARG_ADDR_LO, sent_addr);
                    PHYS_WR32(base0 + NOC_TARG_ADDR_MID, 0u);
                    PHYS_WR32(base0 + NOC_TARG_ADDR_HI, g_my_noc0);
                    PHYS_WR32(base0 + NOC_RET_ADDR_LO, sent_addr);
                    PHYS_WR32(base0 + NOC_RET_ADDR_MID, 0u);
                    PHYS_WR32(base0 + NOC_RET_ADDR_HI, mc);
                    PHYS_WR32(base0 + NOC_PACKET_TAG, 0u);
                    PHYS_WR32(base0 + NOC_CTRL, kMcastCtrl);
                    PHYS_WR32(base0 + NOC_AT_LEN_BE, 16u);
                    PHYS_WR32(base0 + NOC_CMD_CTRL, 1u);
                    ++posted0;
                }
                while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted0) < 0) {}
            }
        }
        while (go_b[0] < ep_m || go_b[4] < ep_m) { FENCE(); }
        FENCE();
        const uint32_t te1 = wall_clock();

        // 3) 120/120-core parallel exp_gu + Fused SFPU GeGLU with double-buffered non-blocking NOC1 writes!
        uint32_t gp0 = 0u, gp1 = 0u;
        my_bank_range(K * n_pairs_m, gp0, gp1);
        uint32_t wr_gu = PHYS_RD32(kNoc1WrAck);
        for (uint32_t gidx = gp0; gidx < gp1; ++gidx) {
            const uint32_t ek = gidx / n_pairs_m;
            const uint32_t p = gidx - ek * n_pairs_m;
            const ExpJob &jb = cur_j[ek];
            const uint32_t rg_k = jb.R >> 3;
            const uint32_t buf_idx = (gidx - gp0) & 1u;
            const uint32_t out_l1 = DG_AUX_L1_ADDR + buf_idx * 2048u;
            if (gidx >= gp0 + 2u) {
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - (wr_gu - 1u)) < 0) {}
            }
            run_mvmul_mt_range(c.dram_noc0, L.exp_gu_dram + jb.eid * exp_gu_stride,
                               p * 2u, p * 2u + 2u, DG_DIM_TILES, DG_WFMT_BFP4, rg_k,
                               x_off[ek], out_l1, 0u, 0u, 1u);
            const uint32_t gp = p * 8u + bank;
            const uint32_t dst_l1 = kHStage + h_off[ek] + gp * jb.R * 32u;
            noc1_write_nb((rank == 0u) ? g_my_noc1 : c.core0_noc1, dst_l1, out_l1, jb.R * 32u, wr_gu, c.bank_sub & 3u);
        }
        if (gp1 > gp0) noc1_wait_writes(wr_gu);
        sync_and_mcast_src(DG_X_ACT_ADDR, kHStage, DG_MOE_TILES * R_tot * 32u);
        const uint32_t te2 = wall_clock();

        // 4) Load-balanced back-to-back exp_dn for all K experts (alternating bank_sub / rot_sub!)
        const uint32_t h_base = (rank == 0u) ? kHStage : DG_X_ACT_ADDR;
        for (uint32_t ek = 0u; ek < K; ++ek) {
            if ((ek & 1u) == 0u) {
                run_exp_dn_acc(cur_j[ek], h_base + h_off[ek], dn_s0, dn_s1, moe_acc_l1);
            } else {
                run_exp_dn_acc(cur_j[ek], h_base + h_off[ek], dn1_s0, dn1_s1, moe_acc1_l1);
            }
        }
        const uint32_t te3 = wall_clock();
        if (rank == 0u) {
            cmd.cyc_sub[3] += (te1 - te0);
            cmd.cyc_sub[4] += (te2 - te1);
            cmd.cyc_sub[5] += (te3 - te2);
        }
    }

    const uint32_t t_flush0 = wall_clock();

    // 1-hop L1-to-L1 reduction: send moe_acc1_l1 -> neighbor core (rot_sub in same bank) at DG_LOCAL_OUT_ADDR, then add!
    sync_chip();
    {
        const uint32_t dst_rank = rot_sub * 8u + bank;
        const uint32_t dst_noc1 = c.all_coords[dst_rank];
        FENCE();
        noc1_write_sync(dst_noc1, DG_LOCAL_OUT_ADDR, DG_W_RING_ADDR + 0x70000u, dn1_ns * N * 64u, c.bank_sub & 3u);
        sync_chip();
        {
            volatile DgMailbox &m = mb();
            m.out_base_l1 = DG_AUX_L1_ADDR + 0x6000u;
            m.x_act_addr = DG_LOCAL_OUT_ADDR;
            m.num_rows = dn_ns * N * 16u;
            m.num_sub = 2u; // 4-RISC add!
            run_cpu_par(12u);
        }
        FENCE();
    }

    // Flush moe_acc_l1 [dn_ns][N][16] FP32 -> 8-bank DG_DSCR_X_TMP2 via sticky Dual-NOC!
    {
        uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
        uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
        for (uint32_t i = 0u; i < dn_ns; ++i) {
            const uint32_t g_strip = (dn_s0 + i) * 8u + bank;
            const uint32_t src_b = DG_AUX_L1_ADDR + 0x6000u + i * N * 64u;
            write_64b_sharded8_dual_sticky(scr + DG_DSCR_X_TMP2, DG_DIM * 4u, g_strip * 64u,
                                           0u, N, src_b, wr0, wr1, c.bank_sub & 3u);
        }
        noc0_wait_writes(wr0);
        noc1_wait_writes(wr1);
    }
    sync_chip();

    // 3c. Mega-Fusion B+C: post_ff_ln1(h1) + post_ff_ln2(h2) -> post_ff_ln(sum) + res * l_sc -> next pre_attn_ln / final_norm!
    {
        const bool write_nxt = is_decoder || (l + 1u < DG_NUM_LAYERS);
        const uint32_t nxt_norm_dram = (l + 1u < DG_NUM_LAYERS) ? (layer_ro(l + 1u).norms_dram + kOffInputLn) : c.final_norm_dram;
        if (rank == 0u) {
            noc0_read_fast(ch0, L.norms_dram + kOffPostFfLn1, DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u);
            noc0_read_fast(ch0, L.norms_dram + kOffPostFfLn2, DG_AUX_L1_ADDR + 0x3000u, DG_DIM * 4u);
            noc0_read_fast(ch0, L.norms_dram + kOffPostFfLn,  DG_AUX_L1_ADDR + 0x6000u, DG_DIM * 4u);
            if (write_nxt) noc0_read_fast(ch0, nxt_norm_dram, DG_AUX_L1_ADDR + 0x9000u, DG_DIM * 4u);
        }
        sync_and_mcast_src(DG_AUX_L1_ADDR, DG_AUX_L1_ADDR, write_nxt ? 0xBC00u : 0x8C00u);
        const float l_sc = is_decoder ? L.dec_layer_scalar : L.enc_layer_scalar;
        const uint32_t n_my = (N > rank) ? ((N - 1u - rank) / c.num_cores + 1u) : 0u;
        if (n_my > 0u) {
            constexpr uint32_t kH2All  = DG_W_RING_ADDR + 0x10000u; // 3 * 11,264 B
            constexpr uint32_t kH1All  = DG_W_RING_ADDR + 0x20000u; // 3 * 11,264 B
            constexpr uint32_t kResAll = DG_W_RING_ADDR + 0x30000u; // 3 * 11,264 B
            constexpr uint32_t kNxtAll = DG_W_RING_ADDR + 0x40000u; // 3 *  5,632 B
            {
                uint32_t rdi = PHYS_RD32(kNoc0RdResp);
                for (uint32_t j = 0u; j < n_my; ++j) {
                    const uint32_t r = rank + j * c.num_cores;
                    const uint32_t r_noc0 = c.dram_ch_noc0[r & 7u];
                    const uint32_t r_off8 = (r >> 3) * DG_DIM * 4u;
                    noc0_read_chunked(r_noc0, scr + DG_DSCR_X_TMP2 + r_off8, kH2All  + j * DG_DIM * 4u, DG_DIM * 4u, 8u, 0u, rdi);
                    noc0_read_chunked(r_noc0, scr + DG_DSCR_X_TMP  + r_off8, kH1All  + j * DG_DIM * 4u, DG_DIM * 4u, 8u, 0u, rdi);
                    noc0_read_chunked(r_noc0, scr + DG_DSCR_X_RES  + r_off8, kResAll + j * DG_DIM * 4u, DG_DIM * 4u, 8u, 0u, rdi);
                }
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
                while (!noc_id_idle(kNoc0, 8u)) {}
                FENCE();
            }
            {
                volatile DgMailbox &m = mb();
                m.num_strips = 5u; // Mega-Fusion B+C!
                m.num_sub = n_my;
                m.k_tiles = write_nxt ? 1u : 0u;
                m.x_act_addr = kH2All;
                m.w_base_l1 = kH1All;
                m.w_ring_slots = kResAll;
                m.out_base_l1 = kNxtAll;
                m.vec_src0 = DG_AUX_L1_ADDR;
                m.vec_out = gl_rv::f32_bits(l_sc);
                run_cpu_par(9u);
            }
            uint32_t wr0 = PHYS_RD32(kNoc0WrAck);
            uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
            uint32_t s_cnt = 0u;
            for (uint32_t j = 0u; j < n_my; ++j) {
                const uint32_t r = rank + j * c.num_cores;
                noc1_write_nb(c.dram_ch_noc1[r & 7u], scr + DG_DSCR_X_RES + (r >> 3) * DG_DIM * 4u,
                              kResAll + j * DG_DIM * 4u, DG_DIM * 4u, wr1, c.bank_sub & 3u);
                if (write_nxt) {
                    const uint32_t sc = r >> 6;
                    const uint32_t lr = r & 63u;
                    const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
                    const uint32_t R_sc = ((M_sc + 7u) >> 3) << 3;
                    write_tiled_row_dual_sticky(c.dram_ch_noc0[sc & 3u], c.dram_ch_noc1[sc & 3u],
                                                scr + DG_DSCR_X_BF16, R_sc, lr,
                                                (const uint16_t *)(kNxtAll + j * DG_DIM * 2u),
                                                DG_W_RING_ADDR + 0x0000u, DG_W_RING_ADDR + 0x0400u,
                                                wr0, wr1, s_cnt, c.bank_sub & 3u);
                }
            }
            noc0_wait_writes(wr0);
            noc1_wait_writes(wr1);
        }
        if (write_nxt) {
            const uint32_t last_sc = n_sc - 1u;
            const uint32_t M_last = N - last_sc * 64u;
            const uint32_t R_last = ((M_last + 7u) >> 3) * 8u;
            if (M_last < R_last && rank < (R_last - M_last)) {
                const uint32_t lr = M_last + rank;
                auto *zb = (uint32_t *)(DG_W_RING_ADDR + 0x0000u);
                for (uint32_t i = 0u; i < 16u; ++i) zb[i] = 0u;
                FENCE();
                uint32_t wr1 = PHYS_RD32(kNoc1WrAck);
                const uint32_t sc_noc1 = c.dram_ch_noc1[last_sc & 3u];
                for (uint32_t kt = 0u; kt < DG_DIM_TILES; ++kt) {
                    const uint32_t dst_a = scr + DG_DSCR_X_BF16 + kt * (R_last * 32u) + lr * 32u;
                    noc1_write_nb(sc_noc1, dst_a, DG_W_RING_ADDR + (dst_a & 63u), 32u, wr1, c.bank_sub & 3u);
                }
                noc1_wait_writes(wr1);
            }
        }
        sync_chip();
    }
    const uint32_t t6 = wall_clock();
    if (rank == 0u) { cmd.cyc_moe_exp += (t6 - t5); cmd.cyc_sub[6] += (t6 - t_flush0); }

    // Optional layer norm debug (token 0, 64B-aligned offset!)
    if ((cmd.flags & 1u) != 0u && rank == 0u) {
        auto *xf = (float *)(DG_AUX_L1_ADDR + 0x0000u);
        noc0_read_fast(ch0, scr + DG_DSCR_X_RES, DG_AUX_L1_ADDR + 0x0000u, DG_DIM * 4u);
        float s = 0.0f;
        for (uint32_t d = 0u; d < DG_DIM; ++d) s += xf[d] * xf[d];
        const uint32_t dst_a = scr + DG_DSCR_LAYER_NORM + l * 4u;
        const uint32_t src_a = DG_AUX_L1_ADDR + 0x3000u + (dst_a & 63u);
        *(float *)src_a = (s > 0.0f) ? (s * gl_rv::fast_rsqrt(s)) : 0.0f;
        FENCE();
        noc1_write_sync(ch0_w, dst_a, src_a, 4u, 0u);
    }
}

// =========================================================================
// ON-DEVICE FUSED LM-HEAD + SOFTCAP(30) + ENTROPY + GUMBEL-MAX + TOP-64!
// =========================================================================
[[gnu::noinline]] static void run_fused_lm_head(uint32_t N) {
    const volatile DgCfg &c = cfg_ro();
    volatile DgCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    const uint32_t scr = c.scratch_dram_addr;
    const uint32_t t0 = wall_clock();

    // Final RMSNorm -> DG_DSCR_X_BF16 was ALREADY computed by Layer 29's Mega-Fusion B+C!

    struct alignas(64) RowAcc {
        float max_v;
        float sum_exp;
        float sum_x_exp;
        uint32_t argmax_id;
        uint32_t gumbel_id;
        float gumbel_val;
        uint32_t top_id[8];
        float top_val[8];
        uint32_t pad[10];
    };
    static_assert(sizeof(RowAcc) == 128, "RowAcc must be 128B");

    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(DG_VOCAB_SPB, s0, s1); // ~136 strips/core!
    const uint32_t n_sc = (N + 63u) >> 6;
    const uint32_t inv_t_bits = gl_rv::f32_bits(cmd.inv_temperature);

    for (uint32_t sc = 0u; sc < n_sc; ++sc) {
        const uint32_t M_sc = ((sc + 1u) * 64u <= N) ? 64u : (N - sc * 64u);
        const uint32_t rg = (M_sc + 7u) >> 3;
        const uint32_t R_sc = rg * 8u;
        load_and_bcast_x_bf16(scr + DG_DSCR_X_BF16, DG_DIM_TILES * R_sc * 32u, sc & 3u);

        auto *accs = (RowAcc *)(DG_AUX_L1_ADDR + 0x0000u); // 64 * 88 B = 5,632 B
        for (uint32_t r = 0u; r < M_sc; ++r) {
            accs[r].max_v = -1e30f;
            accs[r].sum_exp = 0.0f;
            accs[r].sum_x_exp = 0.0f;
            accs[r].argmax_id = 0u;
            accs[r].gumbel_id = 0u;
            accs[r].gumbel_val = -1e30f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                accs[r].top_id[k] = 0u;
                accs[r].top_val[k] = -1e30f;
            }
        }
        FENCE();

        // Process strips in chunks of 16 (16 * 64 * 64 B = 64 KiB <= 192 KiB DG_LOCAL_OUT_ADDR!)
        const uint32_t bits_60_invT = gl_rv::f32_bits(60.0f * cmd.inv_temperature);
        const uint32_t bits_n30_invT = gl_rv::f32_bits(-30.0f * cmd.inv_temperature);
        for (uint32_t st = s0; st < s1; st += 16u) {
            const uint32_t st_end = (st + 16u < s1) ? (st + 16u) : s1;
            const uint32_t n_st = st_end - st;
            run_mvmul_mt_range(c.dram_noc0, c.lm_head_dram, st, st_end, DG_DIM_TILES, c.lm_head_fmt, rg);
            {
                volatile DgMailbox &m = mb();
                m.vec_src0 = bits_60_invT;
                m.vec_src1 = bits_n30_invT;
                run_sfpu(4u, DG_LOCAL_OUT_ADDR, 0u, DG_LOCAL_OUT_ADDR, n_st * (R_sc >> 2), 1u); // 32-wide HW SFPU softcap!
            }
            volatile DgMailbox &m = mb();
            m.x_act_addr = DG_LOCAL_OUT_ADDR;
            m.vec_src0 = DG_AUX_L1_ADDR + 0x0000u;
            m.num_strips = n_st;
            m.num_sub = M_sc;
            m.num_rows = R_sc;
            m.w_ring_slots = st;
            m.w_ring_stride = bank;
            m.k_tiles = cmd.rng_seed ^ (sc * 0x517CC1B7u);
            m.vec_src1 = inv_t_bits;
            m.vec_out = (cmd.flags & DG_FLAG_IGNORE_EOS) ? 1u : 0u;
            run_cpu_par(4u); // CPU_LMH_SOFTCAP_STATS
        }

        // Write per-core RowAcc[M_sc] (64 * 128 B = 8,192 B/core, 8-bank sharded by rank&7!) to DG_DSCR_LMH_PART
        constexpr uint32_t kPartStride = 8192u;
        noc1_write_sync(c.dram_ch_noc1[rank & 7u], scr + DG_DSCR_LMH_PART + (rank >> 3) * kPartStride,
                        DG_AUX_L1_ADDR + 0x0000u, M_sc * sizeof(RowAcc), c.bank_sub & 3u);
        sync_chip();

        // Parallel merge: rank < M_sc batch-reads all 120 cores across 8 DRAM banks into DG_W_RING_ADDR!
        if (rank < M_sc) {
            const uint32_t r = rank;
            auto *all_p = (const RowAcc *)DG_W_RING_ADDR;
            {
                uint32_t rdi = PHYS_RD32(kNoc0RdResp);
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                    noc0_read_chunked(c.dram_ch_noc0[cr & 7u],
                                      scr + DG_DSCR_LMH_PART + (cr >> 3) * kPartStride + r * sizeof(RowAcc),
                                      DG_W_RING_ADDR + cr * sizeof(RowAcc), sizeof(RowAcc), 8u, 0u, rdi);
                }
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
                while (!noc_id_idle(kNoc0, 8u)) {}
                FENCE();
            }
            float g_max = -1e30f, g_se = 0.0f, g_sxe = 0.0f, g_gv = -1e30f;
            uint32_t g_am = 0u, g_gid = 0u;
            uint32_t top_id[DG_TOP_SAMPLE_K];
            float top_val[DG_TOP_SAMPLE_K];
            for (uint32_t k = 0u; k < DG_TOP_SAMPLE_K; ++k) { top_id[k] = 0u; top_val[k] = -1e30f; }

            for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                const RowAcc &P = all_p[cr];
                if (P.max_v > g_max) {
                    const float al = gl_rv::fast_expf(g_max - P.max_v);
                    g_se = g_se * al + P.sum_exp;
                    g_sxe = g_sxe * al + P.sum_x_exp;
                    g_max = P.max_v;
                    g_am = P.argmax_id;
                } else {
                    const float al = gl_rv::fast_expf(P.max_v - g_max);
                    g_se += P.sum_exp * al;
                    g_sxe += P.sum_x_exp * al;
                }
                if (P.gumbel_val > g_gv) { g_gv = P.gumbel_val; g_gid = P.gumbel_id; }
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const float v = P.top_val[k];
                    if (v > top_val[DG_TOP_SAMPLE_K - 1u]) {
                        uint32_t pos = DG_TOP_SAMPLE_K - 1u;
                        while (pos > 0u && v > top_val[pos - 1u]) {
                            top_val[pos] = top_val[pos - 1u]; top_id[pos] = top_id[pos - 1u]; --pos;
                        }
                        top_val[pos] = v; top_id[pos] = P.top_id[k];
                    }
                }
            }
            const float inv_se = (g_se > 0.0f) ? gl_rv::fast_rcp(g_se) : 0.0f;
            // Exact Shannon entropy: H = log(Z) - E[x] = (log(sum_exp) + max_v) - sum_x_exp / sum_exp
            const float ent = fast_logf((g_se > 1e-30f) ? g_se : 1e-30f) + g_max - g_sxe * inv_se;

            auto *out = (DgTokenSample *)(DG_AUX_L1_ADDR + 0x3000u);
            out->sampled_id = g_gid;
            out->argmax_id = g_am;
            out->entropy = (ent > 0.0f) ? ent : 0.0f;
            out->max_logit = g_max;
            for (uint32_t k = 0u; k < DG_TOP_SAMPLE_K; ++k) {
                out->top_id[k] = top_id[k];
                out->top_prob[k] = gl_rv::fast_expf(top_val[k] - g_max) * inv_se;
            }
            FENCE();
            noc1_write_sync(ch0_w, scr + DG_DSCR_LMH_OUT + (sc * 64u + r) * sizeof(DgTokenSample),
                            DG_AUX_L1_ADDR + 0x3000u, sizeof(DgTokenSample), c.bank_sub & 3u);
        }
        sync_chip();
    }
    if (rank == 0u) cmd.cyc_lmh += (wall_clock() - t0);
}

} // namespace

extern "C" void brisc_main() {
    disable_dcache_and_sg();
    g_sync_ep = 0u;
    g_worker_seq = 0u;
    g_mvmul_cfg_key = 0xFFFFFFFFu;
    const volatile DgCfg &c = cfg_ro();
    g_my_noc0 = c.all_coords[c.core_rank];
    g_my_noc1 = c.all_coords[c.core_rank];
    init_tensix();

    volatile DgCmd &cmd = cmd_rw();
    if (c.core_rank == 0u) {
        cmd.done_seq = 0u;
        cmd.status = 1u;
        FENCE();
    }

    uint32_t last_seq = 0u;
    for (;;) {
        if (c.core_rank == 0u) {
            while (cmd.seq == last_seq) { FENCE(); }
            noc0_mcast_all(DG_CMD_ADDR, DG_CMD_ADDR, 128u);
        }
        sync_chip();
        last_seq = cmd.seq;
        const uint32_t op = cmd.cmd;
        if (op == DG_CMD_STOP) {
            volatile DgMailbox &m = mb();
            m.cmd = DG_WCMD_STOP;
            FENCE();
            const uint32_t wseq = ++g_worker_seq;
            m.go = wseq;
            FENCE();
            for (uint32_t r = 1u; r <= 4u; ++r) { while (m.done[r] != wseq) { FENCE(); } }
            sync_chip();
            if (c.core_rank == 0u) { cmd.done_seq = last_seq; FENCE(); }
            break;
        }
        if (op == DG_CMD_PING) {
            sync_chip();
            if (c.core_rank == 0u) { cmd.done_seq = last_seq; FENCE(); }
            continue;
        }
        if (op == DG_CMD_ENCODE || op == DG_CMD_DECODE_CANVAS) {
            const uint32_t t_all = wall_clock();
            if (c.core_rank == 0u) {
                cmd.cyc_total = 0u; cmd.cyc_sc = 0u; cmd.cyc_attn_qkv = 0u; cmd.cyc_attn_fa = 0u;
                for (uint32_t i = 0u; i < 7u; ++i) cmd.cyc_sub[i] = 0u;
                cmd.cyc_attn_o = 0u; cmd.cyc_mlp = 0u; cmd.cyc_moe_rtr = 0u; cmd.cyc_moe_exp = 0u; cmd.cyc_lmh = 0u;
                for (uint32_t i = 0u; i < 5u; ++i) cmd.reserved[i] = 0u;
            }
            const bool is_dec = (op == DG_CMD_DECODE_CANVAS);
            const uint32_t N = cmd.num_tokens;
            const uint32_t start_pos = cmd.start_pos;
            const uint32_t cached_len = cmd.cached_len;

            if (is_dec) {
                const uint32_t ts0 = wall_clock();
                run_self_conditioning(N, cmd.use_self_cond != 0u);
                if (c.core_rank == 0u) cmd.cyc_sc = wall_clock() - ts0;
            } else {
                // Encoder: copy Bank-0 DG_DSCR_X_IN -> 8-bank DG_DSCR_X_RES across 120 cores
                const uint32_t ch0 = c.dram_ch_noc0[0];
                const uint32_t scr = c.scratch_dram_addr;
                for (uint32_t r = c.core_rank; r < N; r += c.num_cores) {
                    noc0_read_fast(ch0, scr + DG_DSCR_X_IN + r * DG_DIM * 4u, DG_AUX_L1_ADDR, DG_DIM * 4u);
                    noc1_write_sync(c.dram_ch_noc1[r & 7u], scr + DG_DSCR_X_RES + (r >> 3) * DG_DIM * 4u,
                                    DG_AUX_L1_ADDR, DG_DIM * 4u, c.bank_sub & 3u);
                }
                sync_chip();
            }

            for (uint32_t l = 0u; l < DG_NUM_LAYERS; ++l) {
                run_dg_layer(l, N, is_dec, start_pos, cached_len);
            }

            if (is_dec) {
                run_fused_lm_head(N);
            }

            sync_chip();
            if (c.core_rank == 0u) {
                cmd.cyc_total = wall_clock() - t_all;
                cmd.done_seq = last_seq;
                FENCE();
            }
        }
    }
}
