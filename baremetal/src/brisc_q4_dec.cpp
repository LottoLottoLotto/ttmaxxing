// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 1-chip Blackhole P150 persistent 5-RISC bare-metal engine for Qwen4-35B-A3B.
// Enforces all Blackhole Hardware Laws:
//   1. Zero fdiv / fsqrt / fcvt.w.s.*rtz (gl_math_rv.h + fast_softplus).
//   2. Per-core 16-byte arrival slots for 120-core sync_chip().
//   3. 16-byte alignment on all NOC0 writes/multicasts; never self-write via NOC0.
//   4. Strict NOC0 DRAM reads (< 6 in-flight), strict NOC1 static-VC DRAM writes (< 3 in-flight).
//   5. Serialized Tensix worker thread_setup() + cfg(185, 0x1E).
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "gl_math_rv.h"
#include "q4_dec_common.h"

extern "C" void *memset(void *dst, int v, unsigned int n) {
    auto *p = (uint8_t *)dst;
    for (unsigned int i = 0u; i < n; ++i) p[i] = uint8_t(v);
    return dst;
}

extern "C" void *memcpy(void *dst, const void *src, unsigned int n) {
    auto *d = (uint8_t *)dst;
    const auto *s = (const uint8_t *)src;
    for (unsigned int i = 0u; i < n; ++i) d[i] = s[i];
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
constexpr uint32_t kNoc1RdResp = kNoc1 + 0x208u;
constexpr uint32_t kNoc1PostedSent = kNoc1 + 0x22Cu;

constexpr uint32_t kSoftReset = 0xFFB121B0u;
constexpr uint32_t kTrisc0Pc = 0xFFB12228u;
constexpr uint32_t kTrisc1Pc = 0xFFB1222Cu;
constexpr uint32_t kTrisc2Pc = 0xFFB12230u;
constexpr uint32_t kTriscPcOvr = 0xFFB12234u;
constexpr uint32_t kNcriscPc = 0xFFB12238u;
constexpr uint32_t kNcriscPcOvr = 0xFFB1223Cu;
constexpr uint32_t kSubResetBits = 0x40000u | 0x7000u;

constexpr float kInvDim = 1.0f / 2048.0f;
constexpr float kInvSqrt2048 = 0.02209708691207961f;  // 1 / sqrt(2048)
constexpr float kInvSqrt128 = 0.08838834764831845f;   // 1 / sqrt(128)
constexpr float kInv128 = 1.0f / 128.0f;
constexpr float kInv256 = 1.0f / 256.0f;
constexpr float kFaAttnScale = 0.0625f;               // 1 / sqrt(256)
constexpr float kDfAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr float kRmsEps = 1e-6f;

static uint32_t g_sync_epoch = 0u;
static uint32_t g_mcast1_ep = 0u;
static uint32_t g_hc_mc_ep = 0u;
static uint32_t g_worker_seq = 0u;
static uint32_t g_mvmul_cfg_key = 0xFFFFFFFFu;
static uint32_t g_my_noc0 = 0u;
static uint32_t g_my_noc1 = 0u;
static uint32_t g_local_ep = 0u;
static uint32_t g_sub_cyc[16]{};

// 2-iter Newton reciprocal (6.7e-6 rel error = 17 bits, >1000x finer than BF16!) for BF16-dest activations.
static inline float fast_rcp_bf16(float x) {
    const uint32_t sign = gl_rv::f32_bits(x) & 0x80000000u;
    const float ax = gl_rv::bits_f32(gl_rv::f32_bits(x) & 0x7FFFFFFFu);
    float y = gl_rv::bits_f32(0x7EF311C3u - gl_rv::f32_bits(ax));
    y = y * (2.0f - ax * y);
    y = y * (2.0f - ax * y);
    return gl_rv::bits_f32(gl_rv::f32_bits(y) | sign);
}

static inline float fast_sigmoid_bf16(float x) {
    if (x >= 16.0f) return 1.0f;
    if (x <= -16.0f) return 0.0f;
    return fast_rcp_bf16(1.0f + gl_rv::fast_expf(-x));
}

static inline float fast_silu_bf16(float x) {
    return x * fast_sigmoid_bf16(x);
}

// Branchless IEEE round-to-nearest-even F32->BF16 (bit-identical to gl_rv::f32_to_bf16 on all finite values!).
static inline uint16_t fast_f32_to_bf16(float f) {
    const uint32_t u = gl_rv::f32_bits(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline const volatile Q4DecCfg &cfg_ro() { return *(const volatile Q4DecCfg *)Q4_CFG_ADDR; }
static inline volatile Q4DecCmd &cmd_rw() { return *(volatile Q4DecCmd *)Q4_CMD_ADDR; }
static inline const volatile Q4LayerDesc &layer_ro(uint32_t l) { return ((const volatile Q4LayerDesc *)Q4_LAYERS_ADDR)[l]; }
static inline const volatile Q4DflashDesc &dflash_ro() { return *(const volatile Q4DflashDesc *)Q4_DFLASH_DESC_ADDR; }
static inline volatile Q4Mailbox &mb() { return *(volatile Q4Mailbox *)Q4_MB_ADDR; }
static inline uint32_t wall_clock() { return PHYS_RD32(0xFFB121F0u); }
static inline void ten_cfg(uint32_t reg, uint32_t val) { PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, val); }

static inline float fast_sqrt_pos(float x) {
    if (x <= 0.0f) return 0.0f;
    return x * gl_rv::fast_rsqrt(x);
}

// High-precision logf(y) for y >= 1.0f with ZERO fdiv/fsqrt/fcvt (~2e-7 rel error).
static inline float fast_logf_ge1(float y) {
    const uint32_t bits = gl_rv::f32_bits(y);
    const int32_t e = int32_t((bits >> 23) & 0xFFu) - 127;
    const float m = gl_rv::bits_f32((bits & 0x007FFFFFu) | 0x3F800000u); // in [1, 2)
    const float u = (m - 1.0f) * gl_rv::fast_rcp(m + 1.0f);             // in [0, 1/3)
    const float u2 = u * u;
    float p = 0.11111111f;
    p = p * u2 + 0.14285715f;
    p = p * u2 + 0.2f;
    p = p * u2 + 0.33333334f;
    p = p * u2 + 1.0f;
    return float(e) * 0.6931471805599453f + 2.0f * u * p;
}

static inline float fast_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return gl_rv::fast_expf(x);
    return fast_logf_ge1(1.0f + gl_rv::fast_expf(x));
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

static inline bool noc_id_idle(uint32_t base, uint32_t id) {
    return (PHYS_RD32(base + kNocOutIdBase + id * 4u) & 0xFFu) == 0u;
}

static inline void copy_u32(uint32_t dst_addr, uint32_t src_addr, uint32_t n_words) {
    auto *d = (uint32_t *)dst_addr;
    const auto *s = (const uint32_t *)src_addr;
    uint32_t i = 0u;
    for (; i + 4u <= n_words; i += 4u) {
        const uint32_t w0 = s[i], w1 = s[i + 1u], w2 = s[i + 2u], w3 = s[i + 3u];
        d[i] = w0; d[i + 1u] = w1; d[i + 2u] = w2; d[i + 3u] = w3;
    }
    for (; i < n_words; ++i) d[i] = s[i];
}

// ---- NOC0 / NOC1 primitives ----

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_raw(uint32_t src_coord, uint32_t src_addr,
                                                                  uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                  uint32_t vc) {
    const uint32_t base = kNoc0 + 0u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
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

[[gnu::noinline, gnu::optimize("Os")]] static void noc1_read_raw(uint32_t src_coord, uint32_t src_addr,
                                                                  uint32_t dst_l1, uint32_t bytes, uint32_t id,
                                                                  uint32_t vc) {
    const uint32_t base = kNoc1 + 0u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_addr);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, src_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_l1);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | (((vc & 3u) | 1u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

static inline void noc0_read_chunked(uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes,
                                     uint32_t id, uint32_t vc, uint32_t &rd_issued) {
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        while ((uint32_t)(rd_issued - PHYS_RD32(kNoc0RdResp)) >= 6u) {}
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc0_read_raw(src_coord, src_addr + off, dst_l1 + off, ch, id, vc);
        ++rd_issued;
        off += ch;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_read_fast(uint32_t src_coord, uint32_t src_addr,
                                                                   uint32_t dst_l1, uint32_t bytes) {
    if (bytes == 0u) return;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(src_coord, src_addr, dst_l1, bytes, 8u, 0u, rd_issued);
    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_issued) < 0) {}
    while (!noc_id_idle(kNoc0, 8u)) {}
    FENCE();
}

static inline void noc0_write_nb(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u) return;
    if (dst_coord == g_my_noc0) {
        if (dst_addr != src_l1) copy_u32(dst_addr, src_l1, bytes >> 2);
        return;
    }
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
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
    while (PHYS_RD32(kNoc0 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while (!noc_id_idle(kNoc0, 9u)) {}
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_write_sync(uint32_t dst_coord, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes) {
    if (bytes == 0u) return;
    if (dst_coord == g_my_noc0) {
        if (dst_addr != src_l1) copy_u32(dst_addr, src_l1, bytes >> 2);
        FENCE();
        return;
    }
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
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
        while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0WrAck) - exp) < 0) {}
        off += ch;
    }
    while (!noc_id_idle(kNoc0, 9u)) {}
    FENCE();
}

static inline void noc1_write_nb(uint32_t dst_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                 uint32_t &wr_issued, uint32_t vc = 0u) {
    if (bytes == 0u) return;
    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 3u) {}
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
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
    while (PHYS_RD32(kNoc1 + 1u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_issued) < 0) {}
    while (!noc_id_idle(kNoc1, 14u)) {}
    FENCE();
}

static inline void noc1_write_l1_nb(uint32_t dst_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                    uint32_t &wr_issued) {
    if (bytes == 0u) return;
    if (dst_noc1 == g_my_noc1) {
        if (dst_addr != src_l1) copy_u32(dst_addr, src_l1, bytes >> 2);
        return;
    }
    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 8u) {}
    const uint32_t base = kNoc1 + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc1);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc1);
    PHYS_WR32(base + NOC_PACKET_TAG, 14u << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    ++wr_issued;
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc1_write_sync(uint32_t dst_noc1, uint32_t dst_addr,
                                                                    uint32_t src_l1, uint32_t bytes, uint32_t vc = 0u) {
    if (bytes == 0u) return;
    uint32_t wr = PHYS_RD32(kNoc1WrAck);
    constexpr uint32_t kMaxChunk = 16384u;
    uint32_t off = 0u;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
        noc1_write_nb(dst_noc1, dst_addr + off, src_l1 + off, ch, wr, vc);
        off += ch;
    }
    noc1_wait_writes(wr);
}

static inline void noc0_write_posted(uint32_t dst_noc0, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    const uint32_t base = kNoc0 + 1u * NOC_CMD_BUF_OFFSET;
    uint32_t posted = PHYS_RD32(kNoc0PostedSent);
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, g_my_noc0);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_noc0);
    PHYS_WR32(base + NOC_PACKET_TAG, 0u);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x80u); // posted unicast write (zero ACK round-trip!)
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    ++posted;
    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted) < 0) {}
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_mcast_all(uint32_t dst_l1, uint32_t src_l1, uint32_t bytes,
                                                                   bool copy_self = false) {
    const volatile Q4DecCfg &c = cfg_ro();
    if (copy_self && dst_l1 != src_l1) {
        copy_u32(dst_l1, src_l1, bytes >> 2);
        FENCE();
    }
    if (c.num_cores <= 1u || bytes == 0u) return;
    const uint32_t base = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);
    const uint32_t nr = c.num_rects;
    uint32_t posted = PHYS_RD32(kNoc0PostedSent);
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        if (x0 == x1 && y0 == y1) continue;
        const uint32_t mcast_coord = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
        uint32_t off = 0u;
        while (off < bytes) {
            const uint32_t rem = bytes - off;
            const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
            while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {}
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
    }
    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted) < 0) {}
    FENCE();
}

// Dual-NOC (NOC0 + NOC1 simultaneous!) posted multicast with strict VC-4 FIFO sentinels!
[[gnu::noinline, gnu::optimize("Os")]] static void noc_mcast_all_dual_root(uint32_t dst_l1, uint32_t src_l1,
                                                                           uint32_t bytes, uint32_t ep_val,
                                                                           uint32_t ep0_addr = 0u,
                                                                           uint32_t ep1_addr = Q4_SYNC_GO_ADDR + 32u) {
    const volatile Q4DecCfg &c = cfg_ro();
    if (c.num_cores <= 1u || bytes == 0u) return;
    if (bytes < 32768u && ep0_addr == 0u) {
        noc0_mcast_all(dst_l1, src_l1, bytes);
        return;
    }
    const uint32_t base0 = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t base1 = kNoc1 + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);
    const uint32_t half = (bytes >> 1) & ~15u;
    const uint32_t nr = c.num_rects;
    uint32_t posted0 = PHYS_RD32(kNoc0PostedSent);
    uint32_t posted1 = PHYS_RD32(kNoc1PostedSent);
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        if (x0 == x1 && y0 == y1) continue;
        const uint32_t mc0 = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
        const uint32_t mc1 = x0 | (y0 << 6) | (x1 << 12) | (y1 << 18);
        uint32_t o0 = 0u, o1 = half;
        while (o0 < half || o1 < bytes) {
            if (o0 < half) {
                const uint32_t rem0 = half - o0;
                const uint32_t ch0 = (rem0 > kMaxChunk) ? kMaxChunk : rem0;
                while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
                PHYS_WR32(base0 + NOC_TARG_ADDR_LO, src_l1 + o0);
                PHYS_WR32(base0 + NOC_TARG_ADDR_MID, 0u);
                PHYS_WR32(base0 + NOC_TARG_ADDR_HI, g_my_noc0);
                PHYS_WR32(base0 + NOC_RET_ADDR_LO, dst_l1 + o0);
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
                const uint32_t rem1 = bytes - o1;
                const uint32_t ch1 = (rem1 > kMaxChunk) ? kMaxChunk : rem1;
                while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
                PHYS_WR32(base1 + NOC_TARG_ADDR_LO, src_l1 + o1);
                PHYS_WR32(base1 + NOC_TARG_ADDR_MID, 0u);
                PHYS_WR32(base1 + NOC_TARG_ADDR_HI, g_my_noc1);
                PHYS_WR32(base1 + NOC_RET_ADDR_LO, dst_l1 + o1);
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
    if (ep0_addr != 0u) {
        volatile uint32_t *s0 = (volatile uint32_t *)ep0_addr;
        s0[0] = ep_val; s0[1] = 0u; s0[2] = 0u; s0[3] = 0u;
    }
    volatile uint32_t *ep1_slot = (volatile uint32_t *)ep1_addr;
    ep1_slot[0] = ep_val; ep1_slot[1] = 0u; ep1_slot[2] = 0u; ep1_slot[3] = 0u;
    FENCE();
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        if (x0 == x1 && y0 == y1) continue;
        if (ep0_addr != 0u) {
            const uint32_t mc0 = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
            while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(base0 + NOC_TARG_ADDR_LO, ep0_addr);
            PHYS_WR32(base0 + NOC_TARG_ADDR_MID, 0u);
            PHYS_WR32(base0 + NOC_TARG_ADDR_HI, g_my_noc0);
            PHYS_WR32(base0 + NOC_RET_ADDR_LO, ep0_addr);
            PHYS_WR32(base0 + NOC_RET_ADDR_MID, 0u);
            PHYS_WR32(base0 + NOC_RET_ADDR_HI, mc0);
            PHYS_WR32(base0 + NOC_PACKET_TAG, 0u);
            PHYS_WR32(base0 + NOC_CTRL, kMcastCtrl);
            PHYS_WR32(base0 + NOC_AT_LEN_BE, 16u);
            PHYS_WR32(base0 + NOC_CMD_CTRL, 1u);
            ++posted0;
        }
        const uint32_t mc1 = x0 | (y0 << 6) | (x1 << 12) | (y1 << 18);
        while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(base1 + NOC_TARG_ADDR_LO, ep1_addr);
        PHYS_WR32(base1 + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base1 + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(base1 + NOC_RET_ADDR_LO, ep1_addr);
        PHYS_WR32(base1 + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base1 + NOC_RET_ADDR_HI, mc1);
        PHYS_WR32(base1 + NOC_PACKET_TAG, 0u);
        PHYS_WR32(base1 + NOC_CTRL, kMcastCtrl);
        PHYS_WR32(base1 + NOC_AT_LEN_BE, 16u);
        PHYS_WR32(base1 + NOC_CMD_CTRL, 1u);
        ++posted1;
    }
    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted0) < 0) {}
    while ((int32_t)(PHYS_RD32(kNoc1PostedSent) - posted1) < 0) {}
    FENCE();
}

static inline void noc_mcast_dual_ep(uint32_t dst_l1, uint32_t src_l1, uint32_t bytes,
                                     uint32_t ep0_addr, uint32_t ep1_addr, uint32_t ep_val) {
    noc_mcast_all_dual_root(dst_l1, src_l1, bytes, ep_val, ep0_addr, ep1_addr);
}

// 2-level bank-tree barrier with posted arrival writes (14:1 on 8 bank leaders in parallel -> 7:1 on Core 0)!
[[gnu::noinline, gnu::optimize("Os")]] static void sync_chip() {
    const volatile Q4DecCfg &c = cfg_ro();
    if (c.num_cores <= 1u) return;
    const uint32_t ep = ++g_sync_epoch;
    volatile uint32_t *go_slot = (volatile uint32_t *)Q4_SYNC_GO_ADDR;
    volatile uint32_t *ep_buf = (volatile uint32_t *)(Q4_SYNC_GO_ADDR + 16u);
    ep_buf[0] = ep; ep_buf[1] = 0u; ep_buf[2] = 0u; ep_buf[3] = 0u;
    FENCE();
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[c.dram_bank], Q4_SYNC_ARR_ADDR + c.bank_sub * 16u, Q4_SYNC_GO_ADDR + 16u, 16u);
        while (*go_slot < ep) { FENCE(); }
        FENCE();
    } else if (c.core_rank > 0u) {
        const uint32_t bw = c.bank_workers;
        for (uint32_t sub = 1u; sub < bw; ++sub) {
            volatile uint32_t *arr = (volatile uint32_t *)(Q4_SYNC_ARR_ADDR + sub * 16u);
            while (*arr < ep) { FENCE(); }
        }
        noc0_write_posted(c.core0_noc0, Q4_SYNC_ARR_ADDR + 256u + c.dram_bank * 16u, Q4_SYNC_GO_ADDR + 16u, 16u);
        while (*go_slot < ep) { FENCE(); }
        FENCE();
    } else {
        const uint32_t bw = c.bank_workers;
        for (uint32_t sub = 1u; sub < bw; ++sub) {
            volatile uint32_t *arr = (volatile uint32_t *)(Q4_SYNC_ARR_ADDR + sub * 16u);
            while (*arr < ep) { FENCE(); }
        }
        const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
        for (uint32_t b = 1u; b < nb; ++b) {
            volatile uint32_t *arr = (volatile uint32_t *)(Q4_SYNC_ARR_ADDR + 256u + b * 16u);
            while (*arr < ep) { FENCE(); }
        }
        go_slot[0] = ep; go_slot[1] = 0u; go_slot[2] = 0u; go_slot[3] = 0u;
        FENCE();
        noc0_mcast_all(Q4_SYNC_GO_ADDR, Q4_SYNC_GO_ADDR, 16u);
    }
}

// Single-barrier 2-level bank-tree gather+reduce+mcast (14:1 on 8 bank leaders -> 7:1 on Core 0 -> mcast payload + go)!
[[gnu::noinline, gnu::optimize("Os")]] static void sync_chip_then_root_impl(void (*root_fn)(void *), void *ctx) {
    const volatile Q4DecCfg &c = cfg_ro();
    if (c.num_cores <= 1u) {
        root_fn(ctx);
        return;
    }
    const uint32_t ep = ++g_sync_epoch;
    volatile uint32_t *go_slot = (volatile uint32_t *)Q4_SYNC_GO_ADDR;
    volatile uint32_t *ep_buf = (volatile uint32_t *)(Q4_SYNC_GO_ADDR + 16u);
    ep_buf[0] = ep; ep_buf[1] = 0u; ep_buf[2] = 0u; ep_buf[3] = 0u;
    FENCE();
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[c.dram_bank], Q4_SYNC_ARR_ADDR + c.bank_sub * 16u, Q4_SYNC_GO_ADDR + 16u, 16u);
        while (*go_slot < ep) { FENCE(); }
        FENCE();
    } else if (c.core_rank > 0u) {
        const uint32_t bw = c.bank_workers;
        for (uint32_t sub = 1u; sub < bw; ++sub) {
            volatile uint32_t *arr = (volatile uint32_t *)(Q4_SYNC_ARR_ADDR + sub * 16u);
            while (*arr < ep) { FENCE(); }
        }
        noc0_write_posted(c.core0_noc0, Q4_SYNC_ARR_ADDR + 256u + c.dram_bank * 16u, Q4_SYNC_GO_ADDR + 16u, 16u);
        while (*go_slot < ep) { FENCE(); }
        FENCE();
    } else {
        const uint32_t bw = c.bank_workers;
        for (uint32_t sub = 1u; sub < bw; ++sub) {
            volatile uint32_t *arr = (volatile uint32_t *)(Q4_SYNC_ARR_ADDR + sub * 16u);
            while (*arr < ep) { FENCE(); }
        }
        const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
        for (uint32_t b = 1u; b < nb; ++b) {
            volatile uint32_t *arr = (volatile uint32_t *)(Q4_SYNC_ARR_ADDR + 256u + b * 16u);
            while (*arr < ep) { FENCE(); }
        }
        root_fn(ctx);
        go_slot[0] = ep; go_slot[1] = 0u; go_slot[2] = 0u; go_slot[3] = 0u;
        FENCE();
        noc0_mcast_all(Q4_SYNC_GO_ADDR, Q4_SYNC_GO_ADDR, 16u);
    }
}

template <typename RootFn>
static inline void sync_chip_then_root(RootFn &&root_fn) {
    sync_chip_then_root_impl([](void *p) { (*static_cast<RootFn *>(p))(); }, &root_fn);
}

[[gnu::noinline, gnu::optimize("Os")]] static void sync_chip_mcast_dual(uint32_t dst_l1, uint32_t src_l1,
                                                                        uint32_t bytes) {
    const volatile Q4DecCfg &c = cfg_ro();
    if (c.num_cores <= 1u) return;
    if (bytes < 32768u) {
        sync_chip_then_root([&]() { noc0_mcast_all(dst_l1, src_l1, bytes); });
        return;
    }
    const uint32_t ep1 = ++g_mcast1_ep;
    sync_chip_then_root([&]() { noc_mcast_all_dual_root(dst_l1, src_l1, bytes, ep1); });
    if (c.core_rank > 0u) {
        volatile uint32_t *ep1_slot = (volatile uint32_t *)(Q4_SYNC_GO_ADDR + 32u);
        while (*ep1_slot < ep1) { FENCE(); }
        FENCE();
    }
}

// Single-barrier dual-buffer multicast: Core 0 sends addr0 on NOC0 and addr1 on NOC1 simultaneously!
[[gnu::noinline, gnu::optimize("Os")]] static void noc_mcast_all_pair_root(uint32_t addr0, uint32_t addr1,
                                                                           uint32_t bytes, uint32_t ep1_val) {
    const volatile Q4DecCfg &c = cfg_ro();
    if (c.num_cores <= 1u || bytes == 0u) return;
    const uint32_t base0 = kNoc0 + 3u * NOC_CMD_BUF_OFFSET;
    const uint32_t base1 = kNoc1 + 3u * NOC_CMD_BUF_OFFSET;
    constexpr uint32_t kMaxChunk = 16384u;
    const uint32_t kMcastCtrl = 0x02u | 0x80u | (4u << 13) | 0x20u | (c.is_silicon ? 0u : 0x100u);
    const uint32_t nr = c.num_rects;
    uint32_t posted0 = PHYS_RD32(kNoc0PostedSent);
    uint32_t posted1 = PHYS_RD32(kNoc1PostedSent);
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        if (x0 == x1 && y0 == y1) continue;
        const uint32_t mc0 = x1 | (y1 << 6) | (x0 << 12) | (y0 << 18);
        const uint32_t mc1 = x0 | (y0 << 6) | (x1 << 12) | (y1 << 18);
        for (uint32_t o = 0u; o < bytes; o += kMaxChunk) {
            const uint32_t rem = bytes - o;
            const uint32_t ch = (rem > kMaxChunk) ? kMaxChunk : rem;
            while (PHYS_RD32(base0 + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(base0 + NOC_TARG_ADDR_LO, addr0 + o);
            PHYS_WR32(base0 + NOC_TARG_ADDR_MID, 0u);
            PHYS_WR32(base0 + NOC_TARG_ADDR_HI, g_my_noc0);
            PHYS_WR32(base0 + NOC_RET_ADDR_LO, addr0 + o);
            PHYS_WR32(base0 + NOC_RET_ADDR_MID, 0u);
            PHYS_WR32(base0 + NOC_RET_ADDR_HI, mc0);
            PHYS_WR32(base0 + NOC_PACKET_TAG, 0u);
            PHYS_WR32(base0 + NOC_CTRL, kMcastCtrl);
            PHYS_WR32(base0 + NOC_AT_LEN_BE, ch);
            PHYS_WR32(base0 + NOC_CMD_CTRL, 1u);
            ++posted0;

            while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
            PHYS_WR32(base1 + NOC_TARG_ADDR_LO, addr1 + o);
            PHYS_WR32(base1 + NOC_TARG_ADDR_MID, 0u);
            PHYS_WR32(base1 + NOC_TARG_ADDR_HI, g_my_noc1);
            PHYS_WR32(base1 + NOC_RET_ADDR_LO, addr1 + o);
            PHYS_WR32(base1 + NOC_RET_ADDR_MID, 0u);
            PHYS_WR32(base1 + NOC_RET_ADDR_HI, mc1);
            PHYS_WR32(base1 + NOC_PACKET_TAG, 0u);
            PHYS_WR32(base1 + NOC_CTRL, kMcastCtrl);
            PHYS_WR32(base1 + NOC_AT_LEN_BE, ch);
            PHYS_WR32(base1 + NOC_CMD_CTRL, 1u);
            ++posted1;
        }
    }
    constexpr uint32_t ep1_addr = Q4_SYNC_GO_ADDR + 32u;
    volatile uint32_t *ep1_slot = (volatile uint32_t *)ep1_addr;
    ep1_slot[0] = ep1_val; ep1_slot[1] = 0u; ep1_slot[2] = 0u; ep1_slot[3] = 0u;
    FENCE();
    for (uint32_t ri = 0u; ri < nr; ++ri) {
        const uint32_t x0 = c.rects[ri][0], y0 = c.rects[ri][1];
        const uint32_t x1 = c.rects[ri][2], y1 = c.rects[ri][3];
        if (x0 == x1 && y0 == y1) continue;
        const uint32_t mc1 = x0 | (y0 << 6) | (x1 << 12) | (y1 << 18);
        while (PHYS_RD32(base1 + NOC_CMD_CTRL) != 0u) {}
        PHYS_WR32(base1 + NOC_TARG_ADDR_LO, ep1_addr);
        PHYS_WR32(base1 + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base1 + NOC_TARG_ADDR_HI, g_my_noc1);
        PHYS_WR32(base1 + NOC_RET_ADDR_LO, ep1_addr);
        PHYS_WR32(base1 + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base1 + NOC_RET_ADDR_HI, mc1);
        PHYS_WR32(base1 + NOC_PACKET_TAG, 0u);
        PHYS_WR32(base1 + NOC_CTRL, kMcastCtrl);
        PHYS_WR32(base1 + NOC_AT_LEN_BE, 16u);
        PHYS_WR32(base1 + NOC_CMD_CTRL, 1u);
        ++posted1;
    }
    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted0) < 0) {}
    while ((int32_t)(PHYS_RD32(kNoc1PostedSent) - posted1) < 0) {}
    FENCE();
}

[[gnu::noinline, gnu::optimize("Os")]] static void sync_chip_mcast_pair(uint32_t addr0, uint32_t addr1,
                                                                        uint32_t bytes) {
    const volatile Q4DecCfg &c = cfg_ro();
    if (c.num_cores <= 1u) return;
    const uint32_t ep1 = ++g_mcast1_ep;
    sync_chip_then_root([&]() { noc_mcast_all_pair_root(addr0, addr1, bytes, ep1); });
    if (c.core_rank > 0u) {
        volatile uint32_t *ep1_slot = (volatile uint32_t *)(Q4_SYNC_GO_ADDR + 32u);
        while (*ep1_slot < ep1) { FENCE(); }
        FENCE();
    }
}

// 2-level bank-tree barrier WITH parallel per-bank reduction callback (8 bank leaders reduce 15 cores in parallel -> Core 0 reduces 8 banks)!
[[gnu::noinline, gnu::optimize("Os")]] static void sync_chip_bank_reduce_impl(void (*bank_fn)(void *), void *bctx,
                                                                              void (*root_fn)(void *), void *rctx) {
    const volatile Q4DecCfg &c = cfg_ro();
    if (c.num_cores <= 1u) {
        bank_fn(bctx);
        root_fn(rctx);
        return;
    }
    const uint32_t ep = ++g_sync_epoch;
    volatile uint32_t *go_slot = (volatile uint32_t *)Q4_SYNC_GO_ADDR;
    volatile uint32_t *ep_buf = (volatile uint32_t *)(Q4_SYNC_GO_ADDR + 16u);
    ep_buf[0] = ep; ep_buf[1] = 0u; ep_buf[2] = 0u; ep_buf[3] = 0u;
    FENCE();
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[c.dram_bank], Q4_SYNC_ARR_ADDR + c.bank_sub * 16u, Q4_SYNC_GO_ADDR + 16u, 16u);
        while (*go_slot < ep) { FENCE(); }
        FENCE();
    } else {
        const uint32_t bw = c.bank_workers;
        for (uint32_t sub = 1u; sub < bw; ++sub) {
            volatile uint32_t *arr = (volatile uint32_t *)(Q4_SYNC_ARR_ADDR + sub * 16u);
            while (*arr < ep) { FENCE(); }
        }
        bank_fn(bctx);
        if (c.core_rank > 0u) {
            noc0_write_posted(c.core0_noc0, Q4_SYNC_ARR_ADDR + 256u + c.dram_bank * 16u, Q4_SYNC_GO_ADDR + 16u, 16u);
            while (*go_slot < ep) { FENCE(); }
            FENCE();
        } else {
            const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
            for (uint32_t b = 1u; b < nb; ++b) {
                volatile uint32_t *arr = (volatile uint32_t *)(Q4_SYNC_ARR_ADDR + 256u + b * 16u);
                while (*arr < ep) { FENCE(); }
            }
            root_fn(rctx);
            go_slot[0] = ep; go_slot[1] = 0u; go_slot[2] = 0u; go_slot[3] = 0u;
            FENCE();
            noc0_mcast_all(Q4_SYNC_GO_ADDR, Q4_SYNC_GO_ADDR, 16u);
        }
    }
}

template <typename BankFn, typename RootFn>
static inline void sync_chip_bank_reduce(BankFn &&bank_fn, RootFn &&root_fn) {
    sync_chip_bank_reduce_impl([](void *p) { (*static_cast<BankFn *>(p))(); }, &bank_fn,
                               [](void *p) { (*static_cast<RootFn *>(p))(); }, &root_fn);
}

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

    auto *mb_w = (volatile uint32_t *)Q4_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(Q4Mailbox) / 4u; ++i) {
        mb_w[i] = 0u;
    }

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();

    PHYS_WR32(kNcriscPc, Q4_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, Q4_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, Q4_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, Q4_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    ten_cfg(185u, 0x1Eu);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 185u * 4u);
    FENCE();

    volatile Q4Mailbox &m = mb();
    m.heartbeat[0] = 1u;
    FENCE();

    PHYS_WR32(kSoftReset, sr0 & ~kSubResetBits);
    FENCE();

    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.heartbeat[r] == 0u) { FENCE(); }
    }
    FENCE();
}

// ---- Tensix MVMUL Engine ----

static void setup_mvmul_cfg(uint32_t wfmt, uint32_t num_rows) {
    const uint32_t key = (wfmt << 8) | num_rows;
    if (key == g_mvmul_cfg_key) return;
    const uint32_t wdf = (wfmt == Q4_WFMT_BFP4 || wfmt == Q4_WFMT_BFP4_NT)     ? uint32_t(DataFormat::BFP4)
                         : (wfmt == Q4_WFMT_BF16_T || wfmt == Q4_WFMT_BF16_NT) ? uint32_t(DataFormat::BF16)
                                                                               : uint32_t(DataFormat::BFP8);
    const uint32_t transpose =
        (wfmt == Q4_WFMT_BF16_NT || wfmt == Q4_WFMT_BFP4_NT || wfmt == Q4_WFMT_BFP8_NT) ? 0u : 1u;
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    ten_cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    ten_cfg(12u, 64u << 16);
    ten_cfg(18u, 1u);
    ten_cfg(64u, (16u << 16) | 0x10u | wdf);
    ten_cfg(68u, 0u);
    ten_cfg(70u, 0x00000001u); // FP32 output pack
    ten_cfg(71u, 0u);
    ten_cfg(72u, wdf | (transpose << 8));
    ten_cfg(73u, 0x03u);
    ten_cfg(86u, (16u << 16) | 16u);
    const uint32_t u1_stride = (num_rows == 1u) ? 64u : ((num_rows == 16u) ? 1024u : 512u);
    ten_cfg(112u, (u1_stride << 16) | 0x10u | bf16);
    ten_cfg(113u, (num_rows == 16u) ? 0x08u : 0u);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
    g_mvmul_cfg_key = key;
}

static inline uint32_t wfmt_tile_bytes(uint32_t wfmt) {
    return (wfmt == Q4_WFMT_BFP4 || wfmt == Q4_WFMT_BFP4_NT) ? 144u
         : (wfmt == Q4_WFMT_BF16_T || wfmt == Q4_WFMT_BF16_NT) ? 512u : 272u;
}

[[gnu::noinline]] static void run_mvmul_range(uint32_t src_coord, uint32_t bank_dram_base, uint32_t s0, uint32_t s1,
                                              uint32_t k_tiles, uint32_t strip_bytes, uint32_t wfmt, uint32_t num_rows,
                                              uint32_t x_act_addr = Q4_X_ACT_ADDR,
                                              uint32_t out_base_l1 = Q4_LOCAL_OUT_ADDR,
                                              uint32_t epilogue_mode = 0u);

// Multi-Tile 4-strip x (rg*8)-row GEMM (rg=1..8, up to 64 rows, handles arbitrary total_k_tiles via 128-tile L1 acc!).
// Input X at x_act_addr: compact BF16 [total_k_tiles][rg*8][16] (stride rg*256 B/tile).
// Output Y at out_base_l1: [n_strips][rg*8][16] FP32 (stride rg*512 B/strip).
[[gnu::noinline]] static void run_mvmul_mt_range(uint32_t src_coord, uint32_t bank_dram_base, uint32_t s0, uint32_t s1,
                                                 uint32_t total_k_tiles, uint32_t strip_bytes, uint32_t wfmt,
                                                 uint32_t rg, uint32_t x_act_addr = Q4_X_ACT_ADDR,
                                                 uint32_t out_base_l1 = Q4_LOCAL_OUT_ADDR,
                                                 uint32_t init_l1_acc = 0u, uint32_t x_stride_rg = 0u,
                                                 uint32_t x_act2_addr = 0u) {
    if (s1 <= s0) return;
    const uint32_t n_strips = s1 - s0;
    const volatile Q4DecCfg &c = cfg_ro();
    volatile Q4Mailbox &m = mb();
    const uint32_t tile_bytes = wfmt_tile_bytes(wfmt);
    const uint32_t rg_stride = (x_stride_rg > 0u) ? x_stride_rg : rg;
    const uint32_t x_tile_b = rg_stride * 256u;
    const uint32_t vc = c.bank_sub & 3u;

    for (uint32_t first_t = 0u; first_t < total_k_tiles; first_t += 128u) {
        const uint32_t ct = (total_k_tiles - first_t < 128u) ? (total_k_tiles - first_t) : 128u;
        const uint32_t chunk_bytes = ct * tile_bytes;
        const uint32_t stride = (chunk_bytes + 4095u) & ~4095u;
        uint32_t ring_slots = ((x_act2_addr != 0u) ? 0x28000u : 0x48000u) / stride;
        if (ring_slots > 8u) ring_slots = 8u;
        if (ring_slots < 2u) ring_slots = 2u;

        setup_mvmul_cfg(wfmt, 16u);
        m.cmd = Q4_WCMD_MVMUL_MT;
        m.num_strips = n_strips;
        m.k_tiles = ct;
        m.wfmt = wfmt;
        m.num_rows = 16u;
        m.w_ring_slots = ring_slots;
        m.w_ring_stride = stride;
        m.out_base_l1 = out_base_l1;
        m.out_stride = 512u;
        m.x_act_addr = x_act_addr + first_t * x_tile_b;
        m.vec_src0 = (x_act2_addr != 0u) ? (x_act2_addr + first_t * x_tile_b) : 0u;
        m.w_base_l1 = Q4_W_RING_ADDR;
        m.num_sub = rg;
        m.x_sub_stride = rg_stride;
        m.vec_mode = 2u;
        m.pack_l1_acc = (first_t > 0u || init_l1_acc != 0u) ? 1u : 0u;
        m.w_ready = 0u;
        m.w_free = 0u;
        m.out_ready = 0u;
        FENCE();
        const uint32_t seq = ++g_worker_seq;
        m.go = seq;
        FENCE();
        while (m.sem_init_done != seq) { FENCE(); }

        uint32_t issued = 0u, landed = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t slot_rd_target[8]{};
        const uint32_t max_inflight = (chunk_bytes > 20480u) ? 2u : 4u;
        uint32_t iss_slot = 0u, lnd_slot = 0u;
        volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 2u * 4u);

        while (landed < n_strips) {
            while (issued < n_strips && (issued - landed) < max_inflight &&
                   (issued < ring_slots || (*unpacked_gpr & 0xFFFFu) > (issued - ring_slots))) {
                const uint32_t ls = s0 + issued;
                noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes + first_t * tile_bytes,
                                  Q4_W_RING_ADDR + iss_slot * stride, chunk_bytes, iss_slot & 7u, vc, rd_issued);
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
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) { FENCE(); }
        }
        g_mvmul_cfg_key = 0xFFFFFFFFu;
        FENCE();
    }
}

[[maybe_unused, gnu::noinline]] static void run_mvmul_mt_list(uint32_t src_coord, const uint32_t *dram_addrs, uint32_t n_strips,
                                                uint32_t total_k_tiles, uint32_t wfmt, uint32_t rg,
                                                uint32_t x_act_addr = Q4_X_ACT_ADDR,
                                                uint32_t out_base_l1 = Q4_LOCAL_OUT_ADDR) {
    if (n_strips == 0u) return;
    const volatile Q4DecCfg &c = cfg_ro();
    volatile Q4Mailbox &m = mb();
    const uint32_t tile_bytes = wfmt_tile_bytes(wfmt);
    const uint32_t x_tile_b = rg * 256u;
    const uint32_t vc = c.bank_sub & 3u;

    for (uint32_t first_t = 0u; first_t < total_k_tiles; first_t += 128u) {
        const uint32_t ct = (total_k_tiles - first_t < 128u) ? (total_k_tiles - first_t) : 128u;
        const uint32_t chunk_bytes = ct * tile_bytes;
        const uint32_t stride = (chunk_bytes + 4095u) & ~4095u;
        uint32_t ring_slots = 0x48000u / stride;
        if (ring_slots > 8u) ring_slots = 8u;
        if (ring_slots < 4u) ring_slots = 4u;

        setup_mvmul_cfg(wfmt, 16u);
        m.cmd = Q4_WCMD_MVMUL_MT;
        m.num_strips = n_strips;
        m.k_tiles = ct;
        m.wfmt = wfmt;
        m.num_rows = 16u;
        m.w_ring_slots = ring_slots;
        m.w_ring_stride = stride;
        m.out_base_l1 = out_base_l1;
        m.out_stride = 512u;
        m.x_act_addr = x_act_addr + first_t * x_tile_b;
        m.vec_src0 = 0u;
        m.w_base_l1 = Q4_W_RING_ADDR;
        m.num_sub = rg;
        m.x_sub_stride = rg;
        m.vec_mode = 2u;
        m.pack_l1_acc = (first_t > 0u) ? 1u : 0u;
        m.w_ready = 0u;
        m.w_free = 0u;
        m.out_ready = 0u;
        FENCE();
        const uint32_t seq = ++g_worker_seq;
        m.go = seq;
        FENCE();
        while (m.sem_init_done != seq) { FENCE(); }

        uint32_t issued = 0u, landed = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t slot_rd_target[8]{};
        const uint32_t max_inflight = (chunk_bytes > 20480u) ? 2u : 4u;
        uint32_t iss_slot = 0u, lnd_slot = 0u;
        volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 2u * 4u);

        while (landed < n_strips) {
            while (issued < n_strips && (issued - landed) < max_inflight &&
                   (issued < ring_slots || (*unpacked_gpr & 0xFFFFu) > (issued - ring_slots))) {
                noc0_read_chunked(src_coord, dram_addrs[issued] + first_t * tile_bytes,
                                  Q4_W_RING_ADDR + iss_slot * stride, chunk_bytes, iss_slot & 7u, vc, rd_issued);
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
        for (uint32_t r = 1u; r <= 4u; ++r) {
            while (m.done[r] != seq) { FENCE(); }
        }
        g_mvmul_cfg_key = 0xFFFFFFFFu;
        FENCE();
    }
}

static inline void my_bank_range(uint32_t spb, uint32_t &s0, uint32_t &s1) {
    const volatile Q4DecCfg &c = cfg_ro();
    s0 = (spb * c.bank_sub) / c.bank_workers;
    s1 = (spb * (c.bank_sub + 1u)) / c.bank_workers;
}

[[gnu::noinline]] static void run_mvmul_range(uint32_t src_coord, uint32_t bank_dram_base, uint32_t s0, uint32_t s1,
                                              uint32_t k_tiles, uint32_t strip_bytes, uint32_t wfmt, uint32_t num_rows,
                                              uint32_t x_act_addr,
                                              uint32_t out_base_l1,
                                              uint32_t epilogue_mode) {
    if (s1 <= s0) return;
    const uint32_t n_strips = s1 - s0;
    const volatile Q4DecCfg &c = cfg_ro();
    volatile Q4Mailbox &m = mb();
    setup_mvmul_cfg(wfmt, num_rows);

    const uint32_t stride = (strip_bytes + 4095u) & ~4095u;
    uint32_t ring_slots = Q4_W_RING_BYTES / stride;
    if (ring_slots > 4u) ring_slots = 4u;
    if (ring_slots < 2u) ring_slots = 2u;

    m.cmd = Q4_WCMD_MVMUL;
    m.num_strips = n_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = num_rows;
    m.w_ring_slots = ring_slots;
    m.w_ring_stride = stride;
    m.out_base_l1 = out_base_l1;
    m.out_stride = num_rows * 64u;
    m.x_act_addr = x_act_addr;
    m.vec_mode = epilogue_mode;
    m.vec_src0 = 0u;
    m.w_base_l1 = Q4_W_RING_ADDR;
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

    uint32_t issued = 0u, landed = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t slot_rd_target[4]{};
    const uint32_t max_inflight = (strip_bytes > 32768u) ? 2u : ring_slots;
    const uint32_t vc = c.bank_sub & 3u;
    uint32_t iss_slot = 0u, lnd_slot = 0u;

    while (landed < n_strips) {
        while (issued < n_strips && (issued - landed) < max_inflight &&
               (issued < ring_slots || m.w_free > (issued - ring_slots))) {
            const uint32_t ls = s0 + issued;
            noc0_read_chunked(src_coord, bank_dram_base + ls * strip_bytes,
                              Q4_W_RING_ADDR + iss_slot * stride, strip_bytes, iss_slot, vc, rd_issued);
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

// Coalesced multi-strip MVMUL with per-strip DRAM address and optional per-strip x_list_addr (1 worker launch!).
[[gnu::noinline]] static void run_mvmul_list(uint32_t src_coord, const uint32_t *dram_addrs, uint32_t x_list_addr,
                                             uint32_t n_strips, uint32_t k_tiles, uint32_t strip_bytes, uint32_t wfmt,
                                             uint32_t num_rows, uint32_t x_act_addr = Q4_X_ACT_ADDR,
                                             uint32_t out_base_l1 = Q4_LOCAL_OUT_ADDR,
                                             uint32_t epilogue_mode = 0u) {
    if (n_strips == 0u) return;
    const volatile Q4DecCfg &c = cfg_ro();
    volatile Q4Mailbox &m = mb();
    setup_mvmul_cfg(wfmt, num_rows);

    const uint32_t stride = (strip_bytes + 4095u) & ~4095u;
    uint32_t ring_slots = Q4_W_RING_BYTES / stride;
    if (ring_slots > 4u) ring_slots = 4u;
    if (ring_slots < 2u) ring_slots = 2u;

    m.cmd = Q4_WCMD_MVMUL;
    m.num_strips = n_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = num_rows;
    m.w_ring_slots = ring_slots;
    m.w_ring_stride = stride;
    m.out_base_l1 = out_base_l1;
    m.out_stride = num_rows * 64u;
    m.x_act_addr = x_act_addr;
    m.vec_mode = epilogue_mode;
    m.vec_src0 = x_list_addr;
    m.w_base_l1 = Q4_W_RING_ADDR;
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

    uint32_t issued = 0u, landed = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t slot_rd_target[4]{};
    const uint32_t max_inflight = (strip_bytes > 32768u) ? 2u : ring_slots;
    const uint32_t vc = c.bank_sub & 3u;
    uint32_t iss_slot = 0u, lnd_slot = 0u;

    while (landed < n_strips) {
        while (issued < n_strips && (issued - landed) < max_inflight &&
               (issued < ring_slots || m.w_free > (issued - ring_slots))) {
            noc0_read_chunked(src_coord, dram_addrs[issued],
                              Q4_W_RING_ADDR + iss_slot * stride, strip_bytes, iss_slot, vc, rd_issued);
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

// Pack 16 BF16 values -> 1 shared BFP8 exponent + 16 sign-magnitude mantissas (exact HW BFP8 format, 0 fdiv/fsqrt!)
[[gnu::noinline, gnu::optimize("O2")]] static void q4_pack_bfp8_row16(const uint16_t *vals, uint8_t *exp_out, uint8_t *dat_out) {
    uint32_t max_exp = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t ua = vals[i] & 0x7FFFu;
        if (ua != 0u) {
            const uint32_t e = ua >> 7;
            if (e > max_exp) max_exp = e;
        }
    }
    *exp_out = uint8_t(max_exp);
    if (max_exp == 0u) {
        for (uint32_t i = 0u; i < 16u; ++i) ((volatile uint8_t *)dat_out)[i] = 0u;
        return;
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t u = vals[i];
        const uint32_t e = (u >> 7) & 0xFFu;
        if (e == 0u) { dat_out[i] = 0u; continue; }
        const uint32_t shift = (max_exp - e) + 1u;
        if (shift >= 9u) { dat_out[i] = 0u; continue; }
        const uint32_t mag8 = 0x80u | (u & 0x7Fu);
        const uint32_t half = 1u << (shift - 1u);
        uint32_t q = mag8 >> shift;
        const uint32_t rem = mag8 & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (q & 1u))) ++q;
        if (q > 127u) q = 127u;
        dat_out[i] = (q != 0u) ? uint8_t(((u >> 8) & 0x80u) | q) : 0u;
    }
}

// Write 1 token's 256-dim K and V into BFP8 paged KV block using 64B-aligned L1 staging (stg_base >= 2,048 B)!
[[gnu::noinline, gnu::optimize("Os")]] static void q4_kv_write_tok_bfp8_nb(
    uint32_t dst_noc1, uint32_t blk_base, uint32_t hk, uint32_t tok,
    const float *kf, const float *vf, uint32_t stg_base, uint32_t &wr_i, uint32_t vc) {
    const uint32_t ks = tok >> 4;
    const uint32_t kr = tok & 15u;
    const uint32_t k_sd = blk_base + hk * Q4_KV_HEAD_BYTES + ks * 4352u;
    const uint32_t v_hd = blk_base + (2u + hk) * Q4_KV_HEAD_BYTES;
    uint16_t tmp_k[16], tmp_v[16];
    for (uint32_t ds = 0u; ds < 16u; ++ds) {
        for (uint32_t c0 = 0u; c0 < 16u; ++c0) {
            tmp_k[c0] = fast_f32_to_bf16(kf[ds * 16u + c0]);
            tmp_v[c0] = fast_f32_to_bf16(vf[ds * 16u + c0]);
        }
        const uint32_t ke_dst = k_sd + ds * 16u + kr;
        const uint32_t kd_dst = k_sd + 256u + ds * 256u + kr * 16u;
        const uint32_t ve_dst = v_hd + ds * 1088u + tok;
        const uint32_t vd_dst = v_hd + ds * 1088u + 64u + tok * 16u;
        const uint32_t ke_src = stg_base + ds * 64u + (ke_dst & 63u);
        const uint32_t kd_src = stg_base + 1024u + ds * 64u + (kd_dst & 63u);
        const uint32_t ve_src = stg_base + 2048u + ds * 64u + (ve_dst & 63u);
        const uint32_t vd_src = stg_base + 3072u + ds * 64u + (vd_dst & 63u);
        q4_pack_bfp8_row16(tmp_k, (uint8_t *)ke_src, (uint8_t *)kd_src);
        q4_pack_bfp8_row16(tmp_v, (uint8_t *)ve_src, (uint8_t *)vd_src);
        FENCE();
        noc1_write_nb(dst_noc1, ke_dst, ke_src, 1u, wr_i, vc);
        noc1_write_nb(dst_noc1, kd_dst, kd_src, 16u, wr_i, vc);
        noc1_write_nb(dst_noc1, ve_dst, ve_src, 1u, wr_i, vc);
        noc1_write_nb(dst_noc1, vd_dst, vd_src, 16u, wr_i, vc);
    }
}

// Tensix SFPU elementwise sigmoid(sig_in_l1) * mul_in_l1 -> out_l1 (n_blk * 64 floats, exact < 5e-7!).
// Pass sig_in_l1 == mul_in_l1 for exact SiLU(x)!
[[gnu::noinline]] static void run_sfpu_sigmul(uint32_t sig_in_l1, uint32_t mul_in_l1, uint32_t out_l1, uint32_t n_blk,
                                              uint32_t mode = 0u, uint32_t n_sub = 1u, uint32_t extra = 0u) {
    volatile Q4Mailbox &m = mb();
    m.cmd = Q4_WCMD_HC_MIX;
    m.vec_mode = mode;
    m.num_strips = n_blk;
    m.num_sub = n_sub;
    m.x_act_addr = sig_in_l1;
    m.w_base_l1 = mul_in_l1;
    m.out_base_l1 = out_l1;
    m.vec_src0 = extra;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
        while (m.done[wrk] != seq) { FENCE(); }
    }
    g_mvmul_cfg_key = 0xFFFFFFFFu;
    FENCE();
}

// Broadcast scratch payload slots at Q4_SYNC_GO_ADDR + 64..960
constexpr uint32_t kBcastInvRms = Q4_SYNC_GO_ADDR + 64u;  // 128 B: float [8][4]
constexpr uint32_t kBcastInj    = Q4_SYNC_GO_ADDR + 192u; // 128 B: float [8][4]
constexpr uint32_t kBcastAb     = Q4_SYNC_GO_ADDR + 320u; // 512 B: float a[32]+b[32] (for current row) or router top8!

// ---- Hyper-Connection (Pass B: [16 local_ds][4 streams] X_HC layout -> ZERO Core-0 red4, ZERO-NOC inject, 16-core local-sync w_down!) ----
// Input: persistent X_HC shard at Q4_X_HC_SHARD_ADDR: [ds_n * 4][num_rows][16] FP32 (idx = i * 4 + st)
// Output: mixed[num_rows][2048] packed as BF16 in Q4_X_ACT_ADDR on ALL 120 cores!
// If use_combine: inj[num_rows][4] broadcast at kBcastInj on ALL 120 cores!
static inline uint32_t wfmt_tb(uint32_t fmt) { return (fmt == Q4_WFMT_BFP4 || fmt == Q4_WFMT_BFP4_NT) ? 144u : 272u; }
static inline uint32_t wfmt_mul(uint32_t fmt) { return (fmt == Q4_WFMT_BFP4 || fmt == Q4_WFMT_BFP4_NT) ? 9u : 17u; }

[[gnu::noinline]] static void run_hc(uint32_t norm_dram, uint32_t w_down_dram, uint32_t w_up_dram,
                                     uint32_t w_inj_dram, bool use_combine, uint32_t M, uint32_t num_rows,
                                     uint32_t hc_fmt = Q4_WFMT_BFP8) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;      // 1 or 2
    const uint32_t hc_s0 = ds0 * 4u;
    const uint32_t hc_n = ds_n * 4u;      // 4 or 8

    const auto *x_hc = (const float *)Q4_X_HC_SHARD_ADDR;
    const uint32_t th0 = wall_clock();

    // 0. Prefetch hc_norm from local DRAM bank ASYNCHRONOUSLY overlapped with Step 1 (hc.ss + barrier)!
    uint32_t rd_ni = PHYS_RD32(kNoc0RdResp);
    noc0_read_chunked(c.dram_noc0, norm_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x1000u, hc_n * 64u, 8u, bank & 3u, rd_ni);

    // 1. Group RMSNorm across 4 streams (2048 dims each) — 4-worker parallel when M > 1!
    const uint32_t red_bytes = M * 16u;
    auto *tx_ss = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
    if (M > 1u) {
        volatile Q4Mailbox &m = mb();
        m.cmd = Q4_WCMD_PF_HELPER;
        m.vec_mode = 22u;
        m.w_ring_slots = 0u;
        m.x_act_addr = Q4_X_HC_SHARD_ADDR;
        m.out_base_l1 = Q4_AUX_L1_ADDR + 0x5000u;
        m.num_strips = ds_n;
        m.num_sub = M;
        m.num_rows = num_rows;
        FENCE();
        const uint32_t seq = ++g_worker_seq;
        m.go = seq;
        FENCE();
        for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
            while (m.done[wrk] != seq) { FENCE(); }
        }
        FENCE();
    } else {
        float local_ss[4]{};
        for (uint32_t i = 0u; i < ds_n; ++i) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t idx = i * 4u + st;
                const float *xp = x_hc + (idx * num_rows) * 16u;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    s0 += xp[k] * xp[k];
                    s1 += xp[k + 1u] * xp[k + 1u];
                    s2 += xp[k + 2u] * xp[k + 2u];
                    s3 += xp[k + 3u] * xp[k + 3u];
                }
                local_ss[st] += (s0 + s1) + (s2 + s3);
            }
        }
        for (uint32_t st = 0u; st < 4u; ++st) tx_ss[st] = local_ss[st];
        FENCE();
    }
    // 2-level bank-tree reduction for ss (14 cores -> bank leader -> 8 bank leaders -> Core 0!)
    if (M > 1u) {
        if (c.bank_sub > 0u) {
            noc0_write_posted(c.all_coords[bank], Q4_REDUCE_BUF_ADDR + c.bank_sub * 1024u, Q4_AUX_L1_ADDR + 0x5000u, red_bytes);
        }
        sync_chip_bank_reduce([&]() {
            const uint32_t bsum_l1 = Q4_W_RING_ADDR + 0x80000u + bank * 1024u;
            volatile Q4Mailbox &m = mb();
            m.cmd = Q4_WCMD_PF_HELPER;
            m.vec_mode = 11u;
            m.w_ring_slots = 0u;
            m.x_act_addr = Q4_AUX_L1_ADDR + 0x5000u;
            m.w_base_l1 = Q4_REDUCE_BUF_ADDR;
            m.out_base_l1 = bsum_l1;
            m.num_strips = c.bank_workers;
            m.num_sub = M;
            FENCE();
            const uint32_t seq = ++g_worker_seq;
            m.go = seq;
            FENCE();
            for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
                while (m.done[wrk] != seq) { FENCE(); }
            }
            FENCE();
            if (rank > 0u) noc0_write_posted(c.core0_noc0, bsum_l1, bsum_l1, red_bytes);
        }, [&]() {
            const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
            volatile Q4Mailbox &m = mb();
            m.cmd = Q4_WCMD_PF_HELPER;
            m.vec_mode = 11u;
            m.w_ring_slots = 1u;
            m.x_act_addr = Q4_W_RING_ADDR + 0x80000u;
            m.out_base_l1 = kBcastInvRms;
            m.num_strips = nb;
            m.num_sub = M;
            FENCE();
            const uint32_t seq = ++g_worker_seq;
            m.go = seq;
            FENCE();
            for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
                while (m.done[wrk] != seq) { FENCE(); }
            }
            FENCE();
            noc0_mcast_all(kBcastInvRms, kBcastInvRms, red_bytes);
        });
    } else {
        if (c.bank_sub > 0u) {
            noc0_write_posted(c.all_coords[bank], Q4_REDUCE_BUF_ADDR + c.bank_sub * 128u, Q4_AUX_L1_ADDR + 0x5000u, red_bytes);
        }
        sync_chip_bank_reduce([&]() {
            auto *bsum = (float *)(Q4_REDUCE_BUF_ADDR + 2048u + bank * 128u);
            const uint32_t bw = c.bank_workers;
            for (uint32_t st = 0u; st < 4u; ++st) {
                float t0 = tx_ss[st], t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                uint32_t sub = 1u;
                for (; sub + 3u < bw; sub += 4u) {
                    t0 += ((const float *)(Q4_REDUCE_BUF_ADDR + (sub + 0u) * 128u))[st];
                    t1 += ((const float *)(Q4_REDUCE_BUF_ADDR + (sub + 1u) * 128u))[st];
                    t2 += ((const float *)(Q4_REDUCE_BUF_ADDR + (sub + 2u) * 128u))[st];
                    t3 += ((const float *)(Q4_REDUCE_BUF_ADDR + (sub + 3u) * 128u))[st];
                }
                for (; sub < bw; ++sub) t0 += ((const float *)(Q4_REDUCE_BUF_ADDR + sub * 128u))[st];
                bsum[st] = (t0 + t1) + (t2 + t3);
            }
            FENCE();
            if (rank > 0u) {
                noc0_write_posted(c.core0_noc0, Q4_REDUCE_BUF_ADDR + 2048u + bank * 128u,
                                  Q4_REDUCE_BUF_ADDR + 2048u + bank * 128u, red_bytes);
            }
        }, [&]() {
            auto *ir = (float *)kBcastInvRms;
            const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tot = 0.0f;
                if (nb == 8u) {
                    const float a0 = ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + 0u * 128u))[st] + ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + 1u * 128u))[st];
                    const float a1 = ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + 2u * 128u))[st] + ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + 3u * 128u))[st];
                    const float a2 = ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + 4u * 128u))[st] + ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + 5u * 128u))[st];
                    const float a3 = ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + 6u * 128u))[st] + ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + 7u * 128u))[st];
                    tot = (a0 + a1) + (a2 + a3);
                } else {
                    for (uint32_t b = 0u; b < nb; ++b) tot += ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + b * 128u))[st];
                }
                ir[st] = gl_rv::fast_rsqrt(tot * kInvDim + kRmsEps);
            }
            FENCE();
            noc0_mcast_all(kBcastInvRms, kBcastInvRms, red_bytes);
        });
    }
    const uint32_t th1 = wall_clock();
    if (rank == 0u) g_sub_cyc[0] += (th1 - th0);

    // 2. Finish prefetched hc_norm DRAM read (already landed during Step 1!), compute hn_f32 + BF16 X_ACT!
    //    (w_inj runs on 16 IDLE cores overlapped with w_down in Step 3 -> ZERO scalar w_inj cost!)
    const auto *ir = (const float *)kBcastInvRms;
    auto *hn_f32 = (float *)Q4_AUX_L1_ADDR;              // max 8 * 8 * 16 = 1024 floats (4 KiB)
    auto *nw_all = (float *)(Q4_AUX_L1_ADDR + 0x1000u);  // hc_n * 64 B (<= 512 B)
    auto *bf16_tx = (uint16_t *)(Q4_AUX_L1_ADDR + 0x2000u); // max 8 * 256 B = 2 KiB
    const uint32_t x_tile_bytes = (num_rows == 1u) ? 32u : 256u;

    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_ni) < 0) {}
    while (!noc_id_idle(kNoc0, 8u)) {}
    FENCE();

    if (M > 1u) {
        volatile Q4Mailbox &m = mb();
        m.cmd = Q4_WCMD_PF_HELPER;
        m.vec_mode = 22u;
        m.w_ring_slots = 1u;
        m.x_act_addr = Q4_X_HC_SHARD_ADDR;
        m.w_base_l1 = Q4_AUX_L1_ADDR + 0x1000u;
        m.vec_src0 = kBcastInvRms;
        m.out_base_l1 = Q4_AUX_L1_ADDR;
        m.vec_out = Q4_AUX_L1_ADDR + 0x2000u;
        m.w_ring_stride = x_tile_bytes;
        m.num_strips = ds_n;
        m.num_sub = M;
        m.num_rows = num_rows;
        FENCE();
        const uint32_t seq = ++g_worker_seq;
        m.go = seq;
        FENCE();
        for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
            while (m.done[wrk] != seq) { FENCE(); }
        }
        FENCE();
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t global_ds = (ds0 + i) * 8u + bank;
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t idx = i * 4u + st;
                const uint32_t g_hc = st * 128u + global_ds;
                noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + g_hc * x_tile_bytes,
                              Q4_AUX_L1_ADDR + 0x2000u + idx * x_tile_bytes, x_tile_bytes);
            }
        }
    } else {
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t global_ds = (ds0 + i) * 8u + bank;
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t idx = i * 4u + st;
                const uint32_t g_hc = st * 128u + global_ds;
                const float *nw = nw_all + idx * 16u;
                uint16_t *txp = bf16_tx + idx * (x_tile_bytes >> 1);
                const float *xp = x_hc + (idx * num_rows) * 16u;
                float *hp = hn_f32 + (idx * num_rows) * 16u;
                const float inv = ir[st];
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    const float v0 = xp[k + 0u] * inv * nw[k + 0u];
                    const float v1 = xp[k + 1u] * inv * nw[k + 1u];
                    const float v2 = xp[k + 2u] * inv * nw[k + 2u];
                    const float v3 = xp[k + 3u] * inv * nw[k + 3u];
                    hp[k + 0u] = v0; hp[k + 1u] = v1; hp[k + 2u] = v2; hp[k + 3u] = v3;
                    txp[k + 0u] = fast_f32_to_bf16(v0);
                    txp[k + 1u] = fast_f32_to_bf16(v1);
                    txp[k + 2u] = fast_f32_to_bf16(v2);
                    txp[k + 3u] = fast_f32_to_bf16(v3);
                }
                FENCE();
                noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + g_hc * x_tile_bytes,
                              Q4_AUX_L1_ADDR + 0x2000u + idx * x_tile_bytes, x_tile_bytes);
            }
        }
    }
    noc0_wait_writes();
    sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_HC_STRIPS * x_tile_bytes);
    const uint32_t th2 = wall_clock();
    if (rank == 0u) g_sub_cyc[1] += (th2 - th1);

    // 3. 64-core split-K w_down + 16-core OVERLAPPED split-K w_inj (on idle bank_sub 8..11, bank 0..3)!
    constexpr uint32_t kHcDownPart  = Q4_X_ACT_ADDR + 0x30000u;  // 4 * 512 B = 2 KiB on each leader (kc==0)
    constexpr uint32_t kHcDownFlag  = Q4_SYNC_ARR_ADDR + 0x0400u; // 4 * 16 B dedicated local-epoch arrival flags!
    constexpr uint32_t kHcLowGather = Q4_X_ACT_ADDR + 0x32000u;  // 16 * 256 B = 4 KiB disjoint gather & mcast!
    constexpr uint32_t kHcInjPart   = Q4_X_ACT_ADDR + 0x34000u;  // 16 * 512 B = 8 KiB partial w_inj on Core 0!
    const uint32_t s_bytes = num_rows * 64u;
    const uint32_t lep = ++g_local_ep;
    if (c.bank_sub < 8u) {
        const uint32_t s = c.bank_sub >> 2;  // 0 or 1
        const uint32_t kc = c.bank_sub & 3u; // 0..3
        const uint32_t g = s * 8u + bank;    // 0..15
        const uint32_t kChunkBytes = 128u * wfmt_tb(hc_fmt);
        const uint32_t wd_sb = Q4_HC_DIM * wfmt_mul(hc_fmt);
        run_mvmul_range(c.dram_noc0, w_down_dram + s * wd_sb + kc * kChunkBytes, 0u, 1u, 128u,
                        kChunkBytes, hc_fmt, num_rows, Q4_X_ACT_ADDR + kc * 128u * x_tile_bytes);
        if (kc > 0u) {
            const uint32_t ldr_coord = c.all_coords[(s * 4u) * 8u + bank];
            noc0_write_sync(ldr_coord, kHcDownPart + kc * s_bytes, Q4_LOCAL_OUT_ADDR, s_bytes);
            auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
            fl[0] = lep; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
            FENCE();
            noc0_write_posted(ldr_coord, kHcDownFlag + kc * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
        } else {
            for (uint32_t kci = 1u; kci < 4u; ++kci) {
                volatile uint32_t *arr = (volatile uint32_t *)(kHcDownFlag + kci * 16u);
                while (*arr < lep) { FENCE(); }
            }
            const auto *p0_all = (const float *)Q4_LOCAL_OUT_ADDR;
            const auto *p1_all = (const float *)(kHcDownPart + 1u * s_bytes);
            const auto *p2_all = (const float *)(kHcDownPart + 2u * s_bytes);
            const auto *p3_all = (const float *)(kHcDownPart + 3u * s_bytes);
            auto *tx_s = (uint16_t *)(Q4_AUX_L1_ADDR + 0x2000u);
            // Exact Tensix SFPU SiLU -> HW RNE BF16 pack in ONE launch!
            auto *wd_sum = (float *)(Q4_AUX_L1_ADDR + 0x2800u); // max 8 * 64 B = 512 B (ends +0x2A00)
            for (uint32_t r = 0u; r < M; ++r) {
                const float *p0 = p0_all + r * 16u;
                const float *p1 = p1_all + r * 16u;
                const float *p2 = p2_all + r * 16u;
                const float *p3 = p3_all + r * 16u;
                float *dst = wd_sum + r * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = (p0[k] + p1[k]) + (p2[k] + p3[k]);
            }
            const uint32_t n_sblk = (M + 3u) >> 2;
            for (uint32_t z = M * 16u; z < n_sblk * 64u; ++z) wd_sum[z] = 0.0f;
            FENCE();
            run_sfpu_sigmul(Q4_AUX_L1_ADDR + 0x2800u, Q4_AUX_L1_ADDR + 0x2800u, Q4_AUX_L1_ADDR + 0x2000u, n_sblk, 4u);
            for (uint32_t r = M; r < num_rows; ++r) {
                auto *tr32 = (uint32_t *)(tx_s + r * 16u);
                for (uint32_t k = 0u; k < 8u; ++k) tr32[k] = 0u;
            }
            FENCE();
            noc0_write_sync(c.core0_noc0, kHcLowGather + g * x_tile_bytes, Q4_AUX_L1_ADDR + 0x2000u, x_tile_bytes);
        }
    } else if (use_combine && bank < 4u && c.bank_sub >= 8u && c.bank_sub < 12u) {
        const uint32_t kc = c.bank_sub - 8u; // 0..3
        const uint32_t k_base = bank * 128u + kc * 32u;
        constexpr uint32_t kInjChunkBytes = 32u * 512u; // 16 KiB
        run_mvmul_range(c.dram_noc0, w_inj_dram + kc * kInjChunkBytes, 0u, 1u, 32u, kInjChunkBytes,
                        Q4_WFMT_BF16_T, num_rows, Q4_X_ACT_ADDR + k_base * x_tile_bytes);
        noc0_write_sync(c.core0_noc0, kHcInjPart + (bank * 4u + kc) * s_bytes, Q4_LOCAL_OUT_ADDR, s_bytes);
    }
    sync_chip_then_root([&]() {
        noc0_mcast_all(kHcLowGather, kHcLowGather, Q4_HC_LOW_STRIPS * x_tile_bytes);
        if (use_combine) {
            const auto *ip = (const float *)kHcInjPart;
            auto *inj = (float *)kBcastInj;
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t st = 0u; st < 4u; ++st) {
                    float tot = 0.0f;
                    for (uint32_t ci = 0u; ci < 16u; ++ci) {
                        tot += ip[(ci * num_rows + r) * 16u + st];
                    }
                    inj[r * 4u + st] = 2.0f * fast_sigmoid_bf16(tot);
                }
            }
            FENCE();
            noc0_mcast_all(kBcastInj, kBcastInj, red_bytes);
        }
    });
    const uint32_t th3 = wall_clock();
    if (rank == 0u) g_sub_cyc[2] += (th3 - th2);

    // 4. w_up ([16 local_ds][4 streams]) reads from kHcLowGather (leaves Q4_X_ACT_ADDR FREE -> ZERO copy_u32 in hc.mix!)
    const bool bal_wup = (c.bank_workers == 15u);
    const uint32_t lep2 = ++g_local_ep;
    const uint32_t wu_sb = Q4_HC_LOWRANK * wfmt_mul(hc_fmt);
    if (bal_wup && c.bank_sub >= 10u && c.bank_sub <= 13u) {
        const uint32_t st_help = c.bank_sub - 10u; // 0..3 for ds = 15
        uint32_t wd_a[5];
        for (uint32_t j = 0u; j < 4u; ++j) wd_a[j] = w_up_dram + (hc_s0 + j) * wu_sb;
        wd_a[4] = w_up_dram + (15u * 4u + st_help) * wu_sb;
        run_mvmul_list(c.dram_noc0, wd_a, 0u, 5u, Q4_HC_LOWRANK >> 4, wu_sb,
                       hc_fmt, num_rows, kHcLowGather, Q4_LOCAL_OUT_ADDR, 1u);
        const uint32_t tgt_coord = c.all_coords[14u * 8u + bank];
        noc0_write_sync(tgt_coord, kHcDownPart + st_help * s_bytes, Q4_LOCAL_OUT_ADDR + 4u * s_bytes, s_bytes);
        auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
        fl[0] = lep2; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
        FENCE();
        noc0_write_sync(tgt_coord, kHcDownFlag + st_help * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
    } else {
        const uint32_t my_n = (bal_wup && c.bank_sub == 14u) ? 4u : hc_n;
        run_mvmul_range(c.dram_noc0, w_up_dram, hc_s0, hc_s0 + my_n, Q4_HC_LOWRANK >> 4, wu_sb,
                        hc_fmt, num_rows, kHcLowGather, Q4_LOCAL_OUT_ADDR, 1u);
    }
    const uint32_t th4 = wall_clock();
    if (rank == 0u) g_sub_cyc[3] += (th4 - th3);
    {
        const auto *su = (const float *)Q4_LOCAL_OUT_ADDR;
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const bool is_helped = (bal_wup && c.bank_sub == 14u && i == 1u);
            if (is_helped) {
                for (uint32_t kci = 0u; kci < 4u; ++kci) {
                    volatile uint32_t *arr = (volatile uint32_t *)(kHcDownFlag + kci * 16u);
                    while (*arr < lep2) { FENCE(); }
                }
            }
            const uint32_t global_ds = (ds0 + i) * 8u + bank;
            if (M > 1u) {
                volatile Q4Mailbox &m = mb();
                m.cmd = Q4_WCMD_PF_HELPER;
                m.vec_mode = 22u;
                m.w_ring_slots = 2u;
                m.x_act_addr = is_helped ? kHcDownPart : (Q4_LOCAL_OUT_ADDR + i * 4u * num_rows * 64u);
                m.w_base_l1 = Q4_AUX_L1_ADDR + i * 4u * num_rows * 64u;
                m.out_base_l1 = Q4_AUX_L1_ADDR + 0x2000u + i * x_tile_bytes;
                m.num_sub = M;
                m.num_rows = num_rows;
                FENCE();
                const uint32_t seq = ++g_worker_seq;
                m.go = seq;
                FENCE();
                for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
                    while (m.done[wrk] != seq) { FENCE(); }
                }
                FENCE();
            } else {
                uint16_t *txp = bf16_tx + i * (x_tile_bytes >> 1);
                const float *u_base = is_helped ? (const float *)kHcDownPart : (su + i * 4u * num_rows * 16u);
                const float *u0 = u_base + (0u * num_rows) * 16u;
                const float *u1 = u_base + (1u * num_rows) * 16u;
                const float *u2 = u_base + (2u * num_rows) * 16u;
                const float *u3 = u_base + (3u * num_rows) * 16u;
                const float *h0 = hn_f32 + ((i * 4u + 0u) * num_rows) * 16u;
                const float *h1 = hn_f32 + ((i * 4u + 1u) * num_rows) * 16u;
                const float *h2 = hn_f32 + ((i * 4u + 2u) * num_rows) * 16u;
                const float *h3 = hn_f32 + ((i * 4u + 3u) * num_rows) * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    const float s0 = (u0[k + 0u] * h0[k + 0u] + u1[k + 0u] * h1[k + 0u]) + (u2[k + 0u] * h2[k + 0u] + u3[k + 0u] * h3[k + 0u]);
                    const float s1 = (u0[k + 1u] * h0[k + 1u] + u1[k + 1u] * h1[k + 1u]) + (u2[k + 1u] * h2[k + 1u] + u3[k + 1u] * h3[k + 1u]);
                    const float s2 = (u0[k + 2u] * h0[k + 2u] + u1[k + 2u] * h1[k + 2u]) + (u2[k + 2u] * h2[k + 2u] + u3[k + 2u] * h3[k + 2u]);
                    const float s3 = (u0[k + 3u] * h0[k + 3u] + u1[k + 3u] * h1[k + 3u]) + (u2[k + 3u] * h2[k + 3u] + u3[k + 3u] * h3[k + 3u]);
                    txp[k + 0u] = fast_f32_to_bf16(0.25f * s0);
                    txp[k + 1u] = fast_f32_to_bf16(0.25f * s1);
                    txp[k + 2u] = fast_f32_to_bf16(0.25f * s2);
                    txp[k + 3u] = fast_f32_to_bf16(0.25f * s3);
                }
                FENCE();
            }
            noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + global_ds * x_tile_bytes,
                          Q4_AUX_L1_ADDR + 0x2000u + i * x_tile_bytes, x_tile_bytes);
        }
        noc0_wait_writes();
    }
    sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DIM_STRIPS * x_tile_bytes);
    if (rank == 0u) g_sub_cyc[4] += (wall_clock() - th4);
}

// ZERO-NOC, ZERO-BARRIER pure local L1 residual inject! Every core already owns Q4_LOCAL_OUT_ADDR[ds0..ds1] & X_HC[ds0..ds1][0..3]!
[[gnu::noinline]] static void gather_and_inject_hc(uint32_t M, uint32_t num_rows) {
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    auto *x_hc = (float *)Q4_X_HC_SHARD_ADDR;
    const auto *y_loc = (const float *)Q4_LOCAL_OUT_ADDR;
    const auto *inj = (const float *)kBcastInj;
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t r = 0u; r < M; ++r) {
            const float *yp = y_loc + (i * num_rows + r) * 16u;
            for (uint32_t st = 0u; st < 4u; ++st) {
                const float ig = inj[r * 4u + st];
                float *xp = x_hc + ((i * 4u + st) * num_rows + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) xp[k] += yp[k] * ig;
            }
        }
    }
}

// ---- Layer 1 PLE (Pass B: [16 local_ds][4 streams] layout -> ZERO value_proj gather/mcast!) ----
[[gnu::noinline, gnu::optimize("Os")]] static void run_ple(const volatile Q4LayerDesc &L, uint32_t M, uint32_t num_rows) {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t x_tile_bytes = (num_rows == 1u) ? 32u : 256u;

    // 1. Load host PLE embedding [M][2048] FP32 from Q4_DSCR_PLE_IN -> BF16 Q4_X_ACT_ADDR on all cores
    if (rank == 0u) {
        noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_PLE_IN, Q4_W_RING_ADDR, M * Q4_DIM * 4u);
        const auto *pe = (const float *)Q4_W_RING_ADDR;
        for (uint32_t ds = 0u; ds < Q4_DIM_STRIPS; ++ds) {
            auto *dst = (uint16_t *)(Q4_X_ACT_ADDR + ds * x_tile_bytes);
            for (uint32_t r = 0u; r < M; ++r) {
                const float *sp = pe + r * Q4_DIM + ds * 16u;
                uint16_t *dp = dst + r * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    dp[k + 0u] = fast_f32_to_bf16(sp[k + 0u]);
                    dp[k + 1u] = fast_f32_to_bf16(sp[k + 1u]);
                    dp[k + 2u] = fast_f32_to_bf16(sp[k + 2u]);
                    dp[k + 3u] = fast_f32_to_bf16(sp[k + 3u]);
                }
            }
            for (uint32_t r = M; r < num_rows; ++r) {
                auto *dp32 = (uint32_t *)(dst + r * 16u);
                for (uint32_t k = 0u; k < 8u; ++k) dp32[k] = 0u;
            }
        }
        FENCE();
    }
    sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DIM_STRIPS * x_tile_bytes);

    // 2. key_proj ([16 local_ds][4 streams]) -> Q4_AUX_L1_ADDR (max 8 * 8 * 64 = 4 KiB)
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    const uint32_t hc_s0 = ds0 * 4u;
    const uint32_t hc_n = ds_n * 4u;
    run_mvmul_range(c.dram_noc0, L.ple_key_dram, hc_s0, hc_s0 + hc_n, Q4_DIM >> 4, Q4_DIM * 17u, Q4_WFMT_BFP8, num_rows);
    copy_u32(Q4_AUX_L1_ADDR, Q4_LOCAL_OUT_ADDR, hc_n * num_rows * 16u);

    // 3. value_proj ([ds0, ds1)) -> stays PURELY LOCAL at Q4_W_RING_ADDR (ZERO gather/mcast/sync!)
    run_mvmul_range(c.dram_noc0, L.ple_val_dram, ds0, ds1, Q4_DIM >> 4, Q4_DIM * 17u, Q4_WFMT_BFP8, num_rows);
    copy_u32(Q4_W_RING_ADDR, Q4_LOCAL_OUT_ADDR, ds_n * num_rows * 16u);

    // 4. Group RMSNorm on key and query (x_hc), then compute dot_kq[M][4]
    auto *x_hc = (float *)Q4_X_HC_SHARD_ADDR;
    auto *key_f = (float *)Q4_AUX_L1_ADDR;
    float ss_k[Q4_MAX_M][4]{}, ss_q[Q4_MAX_M][4]{};
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            const uint32_t idx = i * 4u + st;
            for (uint32_t r = 0u; r < M; ++r) {
                const float *kp = key_f + (idx * num_rows + r) * 16u;
                const float *qp = x_hc + (idx * num_rows + r) * 16u;
                float sk = 0.0f, sq = 0.0f;
                for (uint32_t k = 0u; k < 16u; ++k) { sk += kp[k] * kp[k]; sq += qp[k] * qp[k]; }
                ss_k[r][st] += sk;
                ss_q[r][st] += sq;
            }
        }
    }
    auto *tx = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
    for (uint32_t r = 0u; r < M; ++r) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            tx[r * 8u + st] = ss_k[r][st];
            tx[r * 8u + 4u + st] = ss_q[r][st];
        }
    }
    FENCE();
    constexpr uint32_t kPleRedBuf = Q4_W_RING_ADDR + 0x40000u;
    noc0_write_sync(c.core0_noc0, kPleRedBuf + rank * 256u, Q4_AUX_L1_ADDR + 0x5000u, 256u);
    sync_chip();

    if (rank == 0u) {
        auto *irk = (float *)kBcastInvRms;
        auto *irq = (float *)kBcastInj;
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tk = 0.0f, tq = 0.0f;
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                    const auto *p = (const float *)(kPleRedBuf + cr * 256u);
                    tk += p[r * 8u + st];
                    tq += p[r * 8u + 4u + st];
                }
                irk[r * 4u + st] = gl_rv::fast_rsqrt(tk * kInvDim + kRmsEps);
                irq[r * 4u + st] = gl_rv::fast_rsqrt(tq * kInvDim + kRmsEps);
            }
        }
        FENCE();
        noc0_mcast_all(kBcastInvRms, kBcastInvRms, 256u);
    }
    sync_chip();

    // Compute dot(key_n, qry_n) using contiguous local-bank norm reads!
    const auto *irk = (const float *)kBcastInvRms;
    const auto *irq = (const float *)kBcastInj;
    auto *nk_all = (float *)(Q4_AUX_L1_ADDR + 0x2000u); // max 8 * 64 B = 512 B
    auto *nq_all = (float *)(Q4_AUX_L1_ADDR + 0x2200u); // max 8 * 64 B = 512 B
    noc0_read_fast(c.dram_noc0, L.ple_norm_key_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x2000u, hc_n * 64u);
    noc0_read_fast(c.dram_noc0, L.ple_norm_qry_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x2200u, hc_n * 64u);
    float dot_kq[Q4_MAX_M][4]{};
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            const uint32_t idx = i * 4u + st;
            const float *nk_buf = nk_all + idx * 16u;
            const float *nq_buf = nq_all + idx * 16u;
            for (uint32_t r = 0u; r < M; ++r) {
                const float *kp = key_f + (idx * num_rows + r) * 16u;
                const float *qp = x_hc + (idx * num_rows + r) * 16u;
                const float fk = irk[r * 4u + st], fq = irq[r * 4u + st];
                float d = 0.0f;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    d += (kp[k] * fk * nk_buf[k]) * (qp[k] * fq * nq_buf[k]);
                }
                dot_kq[r][st] += d;
            }
        }
    }
    for (uint32_t r = 0u; r < M; ++r) {
        for (uint32_t st = 0u; st < 4u; ++st) tx[r * 4u + st] = dot_kq[r][st];
    }
    FENCE();
    noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + rank * 128u, Q4_AUX_L1_ADDR + 0x5000u, 128u);
    sync_chip();

    if (rank == 0u) {
        auto *sg = (float *)kBcastInvRms;
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tot = 0.0f;
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                    tot += ((const float *)(Q4_REDUCE_BUF_ADDR + cr * 128u))[r * 4u + st];
                }
                const float g = tot * kInvSqrt2048;
                const float ag = (g < 0.0f) ? -g : g;
                const float clamped = (ag < 1e-6f) ? 1e-6f : ag;
                const float signed_sq = (g < 0.0f) ? -fast_sqrt_pos(clamped) : fast_sqrt_pos(clamped);
                sg[r * 4u + st] = gl_rv::fast_sigmoid(signed_sq);
            }
        }
        FENCE();
        noc0_mcast_all(kBcastInvRms, kBcastInvRms, 128u);
    }
    sync_chip();

    // 5. gv = sigmoid(gate) * val -> Group RMSNorm (norm_conv) -> dilation-3 causal conv1d -> x_hc += gv + conv!
    const auto *sg = (const float *)kBcastInvRms;
    const auto *val_loc = (const float *)Q4_W_RING_ADDR;
    auto *gv_buf = (float *)Q4_AUX_L1_ADDR;
    float ss_gv[Q4_MAX_M][4]{};
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t st = 0u; st < 4u; ++st) {
            const uint32_t idx = i * 4u + st;
            for (uint32_t r = 0u; r < M; ++r) {
                const float sc = sg[r * 4u + st];
                const float *vp = val_loc + (i * num_rows + r) * 16u;
                float *gp = gv_buf + (idx * num_rows + r) * 16u;
                float s = 0.0f;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float v = sc * vp[k];
                    gp[k] = v;
                    s += v * v;
                }
                ss_gv[r][st] += s;
            }
        }
    }
    for (uint32_t r = 0u; r < M; ++r) {
        for (uint32_t st = 0u; st < 4u; ++st) tx[r * 4u + st] = ss_gv[r][st];
    }
    FENCE();
    noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + rank * 128u, Q4_AUX_L1_ADDR + 0x5000u, 128u);
    sync_chip();

    if (rank == 0u) {
        auto *irg = (float *)kBcastInvRms;
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                float tot = 0.0f;
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                    tot += ((const float *)(Q4_REDUCE_BUF_ADDR + cr * 128u))[r * 4u + st];
                }
                irg[r * 4u + st] = gl_rv::fast_rsqrt(tot * kInvDim + kRmsEps);
            }
        }
        FENCE();
        noc0_mcast_all(kBcastInvRms, kBcastInvRms, 128u);
    }
    sync_chip();

    // Dilation-3 causal conv1d (k=4, contiguous [64 strips][9 hist][64B] on local bank!)
    const auto *irg = (const float *)kBcastInvRms;
    auto *nc_all = (float *)(Q4_AUX_L1_ADDR + 0x2000u);   // max 8 * 64 B = 512 B
    auto *cw_all = (float *)(Q4_AUX_L1_ADDR + 0x2200u);   // max 8 * 256 B = 2,048 B
    auto *hist_all = (float *)(Q4_AUX_L1_ADDR + 0x2C00u); // max 8 * 576 B = 4,608 B (ends 0x3E00 < 0x5000!)
    noc0_read_fast(c.dram_noc0, L.ple_norm_conv_dram + hc_s0 * 64u, Q4_AUX_L1_ADDR + 0x2000u, hc_n * 64u);
    noc0_read_fast(c.dram_noc0, L.ple_conv1d_dram + hc_s0 * 256u, Q4_AUX_L1_ADDR + 0x2200u, hc_n * 256u);
    const bool seq_verify = (cmd.flags & 16u) != 0u;
    if (seq_verify) {
        const uint32_t slot = cmd.slot_id[0];
        const uint32_t slot_base = c.ple_conv_base + slot * Q4_PLE_CONV_BANK + hc_s0 * 576u;
        noc0_read_fast(c.dram_noc0, slot_base, Q4_AUX_L1_ADDR + 0x2C00u, hc_n * 576u);
        uint32_t wr_p = PHYS_RD32(kNoc1WrAck);
        uint32_t wr_ptgt[2]{};
        bool p_busy[2]{false, false};
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint32_t i = 0u; i < ds_n; ++i) {
                for (uint32_t st = 0u; st < 4u; ++st) {
                    const uint32_t idx = i * 4u + st;
                    const float *nc_buf = nc_all + idx * 16u;
                    const float *cw_buf = cw_all + idx * 64u;
                    float *hist_buf = hist_all + idx * (Q4_PLE_CONV_HIST * 16u);
                    const float *gp = gv_buf + (idx * num_rows + r) * 16u;
                    float *xp = x_hc + (idx * num_rows + r) * 16u;
                    const float inv = irg[r * 4u + st];
                    float new_gvn[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float gvn = gp[k] * inv * nc_buf[k];
                        new_gvn[k] = gvn;
                        const float *wk = cw_buf + k * 4u;
                        const float cv = wk[0] * hist_buf[0u * 16u + k] + wk[1] * hist_buf[3u * 16u + k] +
                                         wk[2] * hist_buf[6u * 16u + k] + wk[3] * gvn;
                        xp[k] += gp[k] + fast_silu_bf16(cv);
                    }
                    for (uint32_t h = 0u; h < Q4_PLE_CONV_HIST - 1u; ++h) {
                        for (uint32_t k = 0u; k < 16u; ++k) hist_buf[h * 16u + k] = hist_buf[(h + 1u) * 16u + k];
                    }
                    for (uint32_t k = 0u; k < 16u; ++k) hist_buf[8u * 16u + k] = new_gvn[k];
                }
            }
            const uint32_t pb = r & 1u;
            if (p_busy[pb]) {
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_ptgt[pb]) < 0) {}
                p_busy[pb] = false;
            }
            const uint32_t stg_l1 = Q4_W_RING_ADDR + 0x10000u + pb * 0x2000u;
            copy_u32(stg_l1, Q4_AUX_L1_ADDR + 0x2C00u, (hc_n * 576u) >> 2);
            FENCE();
            const uint32_t rb_base = c.ple_rb_conv_base + r * Q4_PLE_CONV_BANK + hc_s0 * 576u;
            noc1_write_nb(c.dram_noc1, rb_base, stg_l1, hc_n * 576u, wr_p, bank & 3u);
            wr_ptgt[pb] = wr_p;
            p_busy[pb] = true;
        }
        noc1_wait_writes(wr_p);
    } else {
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t slot = cmd.slot_id[r];
            const uint32_t slot_base = c.ple_conv_base + slot * Q4_PLE_CONV_BANK + hc_s0 * 576u;
            noc0_read_fast(c.dram_noc0, slot_base, Q4_AUX_L1_ADDR + 0x2C00u, hc_n * 576u);
            for (uint32_t i = 0u; i < ds_n; ++i) {
                for (uint32_t st = 0u; st < 4u; ++st) {
                    const uint32_t idx = i * 4u + st;
                    const float *nc_buf = nc_all + idx * 16u;
                    const float *cw_buf = cw_all + idx * 64u;
                    float *hist_buf = hist_all + idx * (Q4_PLE_CONV_HIST * 16u);
                    const float *gp = gv_buf + (idx * num_rows + r) * 16u;
                    float *xp = x_hc + (idx * num_rows + r) * 16u;
                    const float inv = irg[r * 4u + st];
                    float new_gvn[16];
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float gvn = gp[k] * inv * nc_buf[k];
                        new_gvn[k] = gvn;
                        const float *wk = cw_buf + k * 4u;
                        const float cv = wk[0] * hist_buf[0u * 16u + k] + wk[1] * hist_buf[3u * 16u + k] +
                                         wk[2] * hist_buf[6u * 16u + k] + wk[3] * gvn;
                        xp[k] += gp[k] + fast_silu_bf16(cv);
                    }
                    for (uint32_t h = 0u; h < Q4_PLE_CONV_HIST - 1u; ++h) {
                        for (uint32_t k = 0u; k < 16u; ++k) hist_buf[h * 16u + k] = hist_buf[(h + 1u) * 16u + k];
                    }
                    for (uint32_t k = 0u; k < 16u; ++k) hist_buf[8u * 16u + k] = new_gvn[k];
                }
            }
            FENCE();
            noc1_write_sync(c.dram_noc1, slot_base, Q4_AUX_L1_ADDR + 0x2C00u, hc_n * 576u, bank & 3u);
        }
    }
    sync_chip();
}

// ---- GDN Layer (Pass A: ZERO mix_dram! Direct L1-to-L1 scatter + contiguous local-bank conv + 16-core split-K ab + 4x unrolled S!) ----
// Balanced o_proj ([2048, 4096], 16 spb, 256 K-tiles BFP8) for GDN & FA:
// Splits ds=15's two 128-tile BFP8 chunks across bank_sub=0,1 -> max load drops 2.00x -> 1.50x!
[[gnu::noinline]] static void run_o_proj_balanced(uint32_t mix_out_dram, uint32_t M, uint32_t num_rows,
                                                  uint32_t out_fmt = Q4_WFMT_BFP8) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t x_tile_bytes = (num_rows == 1u) ? 32u : 256u;
    const uint32_t s_bytes = num_rows * 64u;
    const uint32_t out_sb = Q4_GDN_OUT_DIM * wfmt_mul(out_fmt);
    uint32_t os0 = 0u, os1 = 0u;
    my_bank_range(Q4_DIM_SPB, os0, os1);
    const bool bal = (c.bank_workers == 15u);
    if (!bal) {
        run_mvmul_range(c.dram_noc0, mix_out_dram, os0, os1, Q4_GDN_OUT_DIM >> 4, out_sb,
                        out_fmt, num_rows);
        gather_and_inject_hc(M, num_rows);
        return;
    }
    constexpr uint32_t kOProjHelpBuf = Q4_X_ACT_ADDR + 0x30000u;   // 2 * 512 B = 1 KiB on bank_sub==14
    constexpr uint32_t kOProjFlag    = Q4_SYNC_ARR_ADDR + 0x0640u; // 2 * 16 B on bank_sub==14
    const uint32_t kHalfBytes        = 128u * wfmt_tb(out_fmt);
    const uint32_t lep_o = ++g_local_ep;
    const uint32_t my_os1 = (c.bank_sub == 14u) ? (os0 + 1u) : os1;
    run_mvmul_range(c.dram_noc0, mix_out_dram, os0, my_os1, Q4_GDN_OUT_DIM >> 4, out_sb,
                    out_fmt, num_rows);
    if (c.bank_sub < 2u) {
        const uint32_t ch = c.bank_sub; // 0 or 1
        const uint32_t ds15_dram = mix_out_dram + 15u * out_sb + ch * kHalfBytes;
        run_mvmul_range(c.dram_noc0, ds15_dram, 0u, 1u, 128u, kHalfBytes, out_fmt, num_rows,
                        Q4_X_ACT_ADDR + ch * 128u * x_tile_bytes, Q4_LOCAL_OUT_ADDR + s_bytes);
        const uint32_t tgt14 = c.all_coords[14u * 8u + bank];
        noc0_write_sync(tgt14, kOProjHelpBuf + ch * s_bytes, Q4_LOCAL_OUT_ADDR + s_bytes, s_bytes);
        auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
        fl[0] = lep_o; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
        FENCE();
        noc0_write_sync(tgt14, kOProjFlag + ch * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
    } else if (c.bank_sub == 14u) {
        for (uint32_t ch = 0u; ch < 2u; ++ch) {
            volatile uint32_t *arr = (volatile uint32_t *)(kOProjFlag + ch * 16u);
            while (*arr < lep_o) { FENCE(); }
        }
        const auto *p0 = (const float *)(kOProjHelpBuf + 0u * s_bytes);
        const auto *p1 = (const float *)(kOProjHelpBuf + 1u * s_bytes);
        auto *dst1 = (float *)(Q4_LOCAL_OUT_ADDR + s_bytes);
        for (uint32_t r = 0u; r < M; ++r) {
            const float *a = p0 + r * 16u;
            const float *b = p1 + r * 16u;
            float *d = dst1 + r * 16u;
            for (uint32_t k = 0u; k < 16u; k += 4u) {
                d[k + 0u] = a[k + 0u] + b[k + 0u];
                d[k + 1u] = a[k + 1u] + b[k + 1u];
                d[k + 2u] = a[k + 2u] + b[k + 2u];
                d[k + 3u] = a[k + 3u] + b[k + 3u];
            }
        }
    }
    gather_and_inject_hc(M, num_rows);
}

[[gnu::noinline]] static void run_gdn(const volatile Q4LayerDesc &L, uint32_t M, uint32_t num_rows) {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t x_tile_bytes = (num_rows == 1u) ? 32u : 256u;
    const uint32_t s_bytes = num_rows * 64u;

    // Disjoint L1 scatter slots inside Q4_X_ACT_ADDR + 0x20000 (0x058000..0x060000, untouched by qkvz/ab!)
    constexpr uint32_t kGdnQ      = Q4_X_ACT_ADDR + 0x20000u; // 4 KiB: [M][128] FP32
    constexpr uint32_t kGdnK      = Q4_X_ACT_ADDR + 0x21000u; // 4 KiB: [M][128] FP32
    constexpr uint32_t kGdnV      = Q4_X_ACT_ADDR + 0x22000u; // 4 KiB: [M][64] FP32 (stride 256 B/row)
    constexpr uint32_t kGdnZ      = Q4_X_ACT_ADDR + 0x23000u; // 4 KiB: [M][128] FP32 (head leaders)
    constexpr uint32_t kGdnAb     = Q4_X_ACT_ADDR + 0x24000u; // 2 KiB: [M][64] FP32 (bcast)
    constexpr uint32_t kAbPartBuf = Q4_X_ACT_ADDR + 0x26000u; // 8 KiB on Core 0: 4 strips x 4 kc x s_bytes

    // 1. Merged qkvz [12288, 2048] (96 spb, BFP8) across all 120 cores!
    const uint32_t tg0 = wall_clock();
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(Q4_GDN_QKVZ_SPB, s0, s1);
    run_mvmul_range(c.dram_noc0, L.mix_proj_dram, s0, s1, Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.mix_proj_fmt),
                    L.mix_proj_fmt, num_rows);

    // 2a. Batched causal conv1d (k=4) + ONE single SFPU SiLU launch across ALL M rows + direct L1-to-L1 scatter!
    //     Meanwhile bank_sub 11..14 (n_qkv==0!) scatter z and run 16-core split-K BF16 ab 100% OVERLAPPED with conv1d!
    const bool seq_verify = (cmd.flags & 16u) != 0u;
    const uint32_t qkv_s1 = (s1 < 64u) ? s1 : 64u;
    const uint32_t n_qkv = (s0 < qkv_s1) ? (qkv_s1 - s0) : 0u;
    const auto *lo_f = (const float *)Q4_LOCAL_OUT_ADDR;
    auto *cw_all   = (float *)(Q4_AUX_L1_ADDR + 0x0000u); // n_qkv * 256 B (<= 1,792 B)
    auto *hist_all = (float *)(Q4_AUX_L1_ADDR + 0x1000u); // (M+1) * n_qkv * 192 B (<= 12,096 B, ends <= 0x3F40)
    auto *co_all   = (float *)(Q4_AUX_L1_ADDR + 0x4000u); // M * n_qkv * 64 B  (<= 3,584 B, ends <= 0x4E00)
    if (n_qkv > 0u) {
        const uint32_t row_hb = n_qkv * 192u;
        uint32_t rd_c = PHYS_RD32(kNoc0RdResp);
        noc0_read_chunked(c.dram_noc0, L.mix_aux1_dram + s0 * 256u, Q4_AUX_L1_ADDR + 0x0000u,
                          n_qkv * 256u, 8u, bank & 3u, rd_c);
        if (seq_verify) {
            const uint32_t slot = cmd.slot_id[0];
            const uint32_t c_base =
                c.gdn_conv_base + slot * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
            noc0_read_chunked(c.dram_noc0, c_base, Q4_AUX_L1_ADDR + 0x1000u, row_hb, 8u, bank & 3u, rd_c);
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t slot = cmd.slot_id[r];
                const uint32_t c_base =
                    c.gdn_conv_base + slot * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
                noc0_read_chunked(c.dram_noc0, c_base, Q4_AUX_L1_ADDR + 0x1000u + r * row_hb,
                                  row_hb, 8u, bank & 3u, rd_c);
            }
        }
        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_c) < 0) {}
        while (!noc_id_idle(kNoc0, 8u)) {}
        FENCE();

        uint32_t wr_h = PHYS_RD32(kNoc1WrAck);
        const bool fast_sv_conv = seq_verify && (num_rows == 8u);
        if (fast_sv_conv) {
            // 1. Stitch r=0 ([h1,h2,lo[0]]) & r=1 ([h2,lo[0],lo[1]]) rollback conv snapshots before mode 13u updates hist_all,
            //    and write r=2..M-1 ZERO-COPY directly from contiguous strip-major Q4_LOCAL_OUT_ADDR!
            const uint32_t s0_l1 = Q4_AUX_L1_ADDR + 0x1000u + 1u * row_hb;
            const uint32_t s1_l1 = Q4_AUX_L1_ADDR + 0x1000u + 2u * row_hb;
            for (uint32_t i = 0u; i < n_qkv; ++i) {
                const uint32_t hi = Q4_AUX_L1_ADDR + 0x1000u + i * 192u;
                const uint32_t li = Q4_LOCAL_OUT_ADDR + i * 512u;
                copy_u32(s0_l1 + i * 192u + 0u,   hi + 64u, 32u); // h1, h2
                copy_u32(s0_l1 + i * 192u + 128u, li + 0u,  16u); // lo[0]
                if (M > 1u) {
                    copy_u32(s1_l1 + i * 192u + 0u,  hi + 128u, 16u); // h2
                    copy_u32(s1_l1 + i * 192u + 64u, li + 0u,   32u); // lo[0], lo[1]
                }
            }
            FENCE();
            const uint32_t rb_l_off = L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
            noc1_write_nb(c.dram_noc1, c.gdn_rb_conv_base + 0u * c.gdn_conv_slot_stride + rb_l_off, s0_l1, row_hb, wr_h, bank & 3u);
            if (M > 1u) {
                noc1_write_nb(c.dram_noc1, c.gdn_rb_conv_base + 1u * c.gdn_conv_slot_stride + rb_l_off, s1_l1, row_hb, wr_h, bank & 3u);
            }
            for (uint32_t r = 2u; r < M; ++r) {
                const uint32_t rb_r = c.gdn_rb_conv_base + r * c.gdn_conv_slot_stride + rb_l_off;
                for (uint32_t i = 0u; i < n_qkv; ++i) {
                    noc1_write_nb(c.dram_noc1, rb_r + i * 192u,
                                  Q4_LOCAL_OUT_ADDR + (i * 8u + (r - 2u)) * 64u, 192u, wr_h, bank & 3u);
                }
            }
            // 2. 4-worker -O2 PF_GDN_CONV1D (mode 13u) -> strip-major co_all[n_qkv][8][16] overlapped with NOC1 writes!
            {
                volatile Q4Mailbox &m = mb();
                m.cmd = Q4_WCMD_PF_HELPER;
                m.vec_mode = 13u;
                m.w_ring_slots = 0u;
                m.x_act_addr = Q4_LOCAL_OUT_ADDR;
                m.w_base_l1 = Q4_AUX_L1_ADDR + 0x0000u;
                m.out_base_l1 = Q4_AUX_L1_ADDR + 0x4000u;
                m.vec_src0 = Q4_AUX_L1_ADDR + 0x1000u;
                m.num_strips = n_qkv;
                m.num_sub = M;
                m.num_rows = 8u;
                FENCE();
                const uint32_t seq = ++g_worker_seq;
                m.go = seq;
                FENCE();
                for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
                    while (m.done[wrk] != seq) { FENCE(); }
                }
                FENCE();
            }
            run_sfpu_sigmul(Q4_AUX_L1_ADDR + 0x4000u, Q4_AUX_L1_ADDR + 0x4000u, Q4_AUX_L1_ADDR + 0x4000u, n_qkv * 2u);
            noc1_wait_writes(wr_h);

            // 3. Contiguous M*64 B (512 B) dual-NOC strip-major q/k/v scatter (8x fewer NOC writes!)
            const uint32_t strip_b = M * 64u;
            uint32_t wr1_sc = PHYS_RD32(kNoc1WrAck);
            bool used_n1_sc = false;
            for (uint32_t i = 0u; i < n_qkv; ++i) {
                const uint32_t g = (s0 + i) * 8u + bank;
                const uint32_t src_l1 = Q4_AUX_L1_ADDR + 0x4000u + i * 512u;
                if (g < 256u) {
                    const bool is_k = (g >= 128u);
                    const uint32_t kh = (g & 127u) >> 3;
                    const uint32_t dst_addr = (is_k ? kGdnK : kGdnQ) + (g & 7u) * 512u;
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t vh = (kh << 1) | p;
                        const uint32_t b_dst = vh >> 2;
                        const uint32_t lh = vh & 3u;
                        for (uint32_t vs = 0u; vs < 3u; ++vs) {
                            const uint32_t dst_rank = (lh * 3u + vs) * 8u + b_dst;
                            if (p == 0u) {
                                noc0_write_nb(c.all_coords[dst_rank], dst_addr, src_l1, strip_b);
                            } else {
                                noc1_write_l1_nb(c.all_coords[dst_rank], dst_addr, src_l1, strip_b, wr1_sc);
                                used_n1_sc = true;
                            }
                        }
                    }
                } else {
                    const uint32_t vg = g - 256u;
                    const uint32_t vh = vg >> 3;
                    const uint32_t d0 = (vg & 7u) * 16u;
                    const uint32_t vs = (d0 < 48u) ? 0u : ((d0 < 96u) ? 1u : 2u);
                    const uint32_t vs_s = (d0 - ((vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u))) >> 4;
                    const uint32_t dst_rank = ((vh & 3u) * 3u + vs) * 8u + (vh >> 2);
                    const uint32_t dst_addr = kGdnV + vs_s * 512u;
                    if ((vh & 1u) == 0u) {
                        noc0_write_nb(c.all_coords[dst_rank], dst_addr, src_l1, strip_b);
                    } else {
                        noc1_write_l1_nb(c.all_coords[dst_rank], dst_addr, src_l1, strip_b, wr1_sc);
                        used_n1_sc = true;
                    }
                }
            }
            if (used_n1_sc) noc1_wait_writes(wr1_sc);
        } else {
        if (seq_verify) {
            // Causal sequential conv1d across r=0..M-1 in-place + snapshot each step to gdn_rb_conv!
            for (uint32_t r = 0u; r < M; ++r) {
                float *co_r = co_all + r * (n_qkv * 16u);
                for (uint32_t i = 0u; i < n_qkv; ++i) {
                    const float *cw = cw_all + i * 64u;
                    float *hb = hist_all + i * 48u;
                    const float *cur = lo_f + (i * num_rows + r) * 16u;
                    float *co = co_r + i * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float *wk = cw + k * 4u;
                        const float h0 = hb[0u * 16u + k], h1 = hb[1u * 16u + k], h2 = hb[2u * 16u + k];
                        const float c3 = cur[k];
                        co[k] = (wk[0] * h0 + wk[1] * h1) + (wk[2] * h2 + wk[3] * c3);
                        hb[0u * 16u + k] = h1;
                        hb[1u * 16u + k] = h2;
                        hb[2u * 16u + k] = c3;
                    }
                }
                const uint32_t snap_l1 = Q4_AUX_L1_ADDR + 0x1000u + (r + 1u) * row_hb;
                copy_u32(snap_l1, Q4_AUX_L1_ADDR + 0x1000u, row_hb >> 2);
                FENCE();
                const uint32_t rb_base =
                    c.gdn_rb_conv_base + r * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
                noc1_write_nb(c.dram_noc1, rb_base, snap_l1, row_hb, wr_h, bank & 3u);
            }
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                float *hb_r = hist_all + r * (n_qkv * 48u);
                float *co_r = co_all + r * (n_qkv * 16u);
                for (uint32_t i = 0u; i < n_qkv; ++i) {
                    const float *cw = cw_all + i * 64u;
                    float *hb = hb_r + i * 48u;
                    const float *cur = lo_f + (i * num_rows + r) * 16u;
                    float *co = co_r + i * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float *wk = cw + k * 4u;
                        const float h0 = hb[0u * 16u + k], h1 = hb[1u * 16u + k], h2 = hb[2u * 16u + k];
                        const float c3 = cur[k];
                        co[k] = (wk[0] * h0 + wk[1] * h1) + (wk[2] * h2 + wk[3] * c3);
                        hb[0u * 16u + k] = h1;
                        hb[1u * 16u + k] = h2;
                        hb[2u * 16u + k] = c3;
                    }
                }
            }
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t slot = cmd.slot_id[r];
                const uint32_t c_base =
                    c.gdn_conv_base + slot * c.gdn_conv_slot_stride + L.sub_idx * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
                noc1_write_nb(c.dram_noc1, c_base, Q4_AUX_L1_ADDR + 0x1000u + r * row_hb, row_hb, wr_h, bank & 3u);
            }
        }
        const uint32_t tot_c = M * n_qkv;
        const uint32_t n_cblk = (tot_c + 3u) >> 2;
        for (uint32_t z = tot_c * 16u; z < n_cblk * 64u; ++z) co_all[z] = 0.0f;
        FENCE();
        run_sfpu_sigmul(Q4_AUX_L1_ADDR + 0x4000u, Q4_AUX_L1_ADDR + 0x4000u, Q4_AUX_L1_ADDR + 0x4000u, n_cblk);
        noc1_wait_writes(wr_h);

        // Dual-NOC scatter q/k/v for all M rows directly L1-to-L1 to the 96 GDN cores!
        uint32_t wr1_sc = PHYS_RD32(kNoc1WrAck);
        bool used_n1_sc = false;
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t row_co_l1 = Q4_AUX_L1_ADDR + 0x4000u + r * n_qkv * 64u;
            for (uint32_t i = 0u; i < n_qkv; ++i) {
                const uint32_t g = (s0 + i) * 8u + bank;
                const uint32_t src_l1 = row_co_l1 + i * 64u;
                if (g < 256u) {
                    const bool is_k = (g >= 128u);
                    const uint32_t kh = (g & 127u) >> 3;
                    const uint32_t off_b = (r * 128u + (g & 7u) * 16u) * 4u;
                    const uint32_t dst_addr = (is_k ? kGdnK : kGdnQ) + off_b;
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t vh = (kh << 1) | p;
                        const uint32_t b_dst = vh >> 2;
                        const uint32_t lh = vh & 3u;
                        for (uint32_t vs = 0u; vs < 3u; ++vs) {
                            const uint32_t dst_rank = (lh * 3u + vs) * 8u + b_dst;
                            if (p == 0u) {
                                noc0_write_nb(c.all_coords[dst_rank], dst_addr, src_l1, 64u);
                            } else {
                                noc1_write_l1_nb(c.all_coords[dst_rank], dst_addr, src_l1, 64u, wr1_sc);
                                used_n1_sc = true;
                            }
                        }
                    }
                } else {
                    const uint32_t vg = g - 256u;
                    const uint32_t vh = vg >> 3;
                    const uint32_t d0 = (vg & 7u) * 16u;
                    const uint32_t vs = (d0 < 48u) ? 0u : ((d0 < 96u) ? 1u : 2u);
                    const uint32_t v_off = d0 - ((vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u));
                    const uint32_t dst_rank = ((vh & 3u) * 3u + vs) * 8u + (vh >> 2);
                    if ((vh & 1u) == 0u) {
                        noc0_write_nb(c.all_coords[dst_rank], kGdnV + r * 256u + v_off * 4u, src_l1, 64u);
                    } else {
                        noc1_write_l1_nb(c.all_coords[dst_rank], kGdnV + r * 256u + v_off * 4u, src_l1, 64u, wr1_sc);
                        used_n1_sc = true;
                    }
                }
            }
        }
        if (used_n1_sc) noc1_wait_writes(wr1_sc);
        }
    }
    // Scatter z (strips s >= 64 -> g = 512..767) directly L1-to-L1 to head leaders (vs==0 for r<r_mid, vs==1 for r>=r_mid)!
    const uint32_t r_mid_gdn = (M > 1u) ? ((M + 1u) >> 1) : 1u;
    for (uint32_t s = (s0 > 64u ? s0 : 64u); s < s1; ++s) {
        const uint32_t i = s - s0;
        const uint32_t zg = (s * 8u + bank) - 512u;
        const uint32_t vh = zg >> 3;
        const uint32_t d0 = (zg & 7u) * 16u;
        const uint32_t base_rank = ((vh & 3u) * 3u) * 8u + (vh >> 2);
        const uint32_t dst_c0 = c.all_coords[base_rank];
        const uint32_t dst_c1 = c.all_coords[base_rank + 8u];
        for (uint32_t r = 0u; r < M; ++r) {
            if (r < r_mid_gdn) {
                noc0_write_nb(dst_c0, kGdnZ + (r * 128u + d0) * 4u,
                              Q4_LOCAL_OUT_ADDR + (i * num_rows + r) * 64u, 64u);
            } else {
                noc0_write_nb(dst_c1, kGdnZ + ((r - r_mid_gdn) * 128u + d0) * 4u,
                              Q4_LOCAL_OUT_ADDR + (i * num_rows + r) * 64u, 64u);
            }
        }
    }
    noc0_wait_writes();
    // 2b. 16-core split-K exact BF16 ab on z-only cores (bank_sub = 11..14, overlapped with conv1d on bank_sub 0..9!)
    if (bank < 4u && c.bank_sub >= 11u && c.bank_sub < 15u) {
        const uint32_t kc = c.bank_sub - 11u;
        constexpr uint32_t kAbChunkBytes = 32u * 512u; // 16 KiB
        run_mvmul_range(c.dram_noc0, L.mix_aux0_dram + kc * kAbChunkBytes, 0u, 1u, 32u, kAbChunkBytes,
                        Q4_WFMT_BF16_T, num_rows, Q4_X_ACT_ADDR + kc * 32u * x_tile_bytes);
        noc0_write_sync(c.core0_noc0, kAbPartBuf + (bank * 4u + kc) * s_bytes, Q4_LOCAL_OUT_ADDR, s_bytes);
    }
    sync_chip_then_root([&]() {
        const auto *abp = (const float *)kAbPartBuf;
        auto *ab = (float *)kGdnAb;
        for (uint32_t r = 0u; r < M; ++r) {
            for (uint32_t st = 0u; st < 4u; ++st) {
                const float *p0 = abp + ((st * 4u + 0u) * num_rows + r) * 16u;
                const float *p1 = abp + ((st * 4u + 1u) * num_rows + r) * 16u;
                const float *p2 = abp + ((st * 4u + 2u) * num_rows + r) * 16u;
                const float *p3 = abp + ((st * 4u + 3u) * num_rows + r) * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    ab[r * 64u + st * 16u + k] = (p0[k] + p1[k]) + (p2[k] + p3[k]);
                }
            }
        }
        FENCE();
        noc0_mcast_all(kGdnAb, kGdnAb, M * 256u);
    });
    const uint32_t tg1 = wall_clock();
    if (rank == 0u) g_sub_cyc[5] += (tg1 - tg0);

    // 3. Exact IEEE FP32 Delta Recurrence on 96 cores via 32-lane Tensix SFPU (Q4_WCMD_GDN_SFPU)!
    if (c.bank_sub < 12u) {
        const uint32_t lh = c.bank_sub / 3u;
        const uint32_t vs = c.bank_sub % 3u;
        const uint32_t vh = bank * 4u + lh;
        const uint32_t v0 = (vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u);
        const uint32_t vn = (vs == 2u) ? 32u : 48u;
        const uint32_t n_vb = vn >> 2;

        // ONE local-bank 768 B read for [neg_exp_a 128B][dt_bias 128B][gdn_norm 512B]!
        noc0_read_fast(c.dram_noc0, L.mix_aux2_dram, Q4_AUX_L1_ADDR + 0x0000u, 768u);
        const auto *neg_exp_a = (const float *)(Q4_AUX_L1_ADDR + 0x0000u);
        const auto *dt_bias   = (const float *)(Q4_AUX_L1_ADDR + 0x0080u);
        auto *out_h = (float *)(Q4_AUX_L1_ADDR + 0x0C00u); // 8 * 512 B = 4 KiB
        // 3-slot S_buf ring (0x00000, 0x06000, 0x0C000) with per-slot trid (8..10) + 2-slot ping-pong kq/v_rep!
        // Overlaps DRAM read(r+1) + BRISC prep(r+1) + SFPU(r) + DRAM write(r-1)!
        constexpr uint32_t kKqRep0 = Q4_W_RING_ADDR + 0x12000u; // 4 KiB
        constexpr uint32_t kKqRep1 = Q4_W_RING_ADDR + 0x13000u; // 4 KiB
        constexpr uint32_t kVRep0  = Q4_W_RING_ADDR + 0x14000u; // 3 KiB
        constexpr uint32_t kVRep1  = Q4_W_RING_ADDR + 0x14C00u; // 3 KiB (ends +0x15800)

        const auto *ab = (const float *)kGdnAb;
        const float nea = neg_exp_a[vh];
        const float dtb = dt_bias[vh];
        const uint32_t tot_sb = vn * 512u;
        auto s_dram_for = [&](uint32_t row_idx) -> uint32_t {
            const uint32_t sl = cmd.slot_id[row_idx];
            return c.gdn_state_base + sl * c.gdn_slot_stride +
                   L.sub_idx * Q4_GDN_LAYER_STATE_BANK + lh * Q4_GDN_HEAD_STATE_BYTES + v0 * 512u;
        };
        const bool fast_sv_qkv = seq_verify && (num_rows == 8u);
        auto prep_row = [&](uint32_t r_idx, uint32_t kq_l1, uint32_t vr_l1, uint32_t &dec_bits, uint32_t &bet_bits) {
            float sq0 = 0.0f, sq1 = 0.0f, sk0 = 0.0f, sk1 = 0.0f;
            if (fast_sv_qkv) {
                for (uint32_t kg = 0u; kg < 8u; ++kg) {
                    const auto *qs = (const float *)(kGdnQ + (kg * 8u + r_idx) * 64u);
                    const auto *ks = (const float *)(kGdnK + (kg * 8u + r_idx) * 64u);
                    for (uint32_t d = 0u; d < 16u; d += 2u) {
                        sq0 += qs[d] * qs[d]; sq1 += qs[d + 1u] * qs[d + 1u];
                        sk0 += ks[d] * ks[d]; sk1 += ks[d + 1u] * ks[d + 1u];
                    }
                }
            } else {
                const auto *q_vec = (const float *)(kGdnQ + r_idx * 512u);
                const auto *k_vec = (const float *)(kGdnK + r_idx * 512u);
                for (uint32_t d = 0u; d < 128u; d += 2u) {
                    const float q0 = q_vec[d], q1 = q_vec[d + 1u];
                    const float k0 = k_vec[d], k1 = k_vec[d + 1u];
                    sq0 += q0 * q0; sq1 += q1 * q1;
                    sk0 += k0 * k0; sk1 += k1 * k1;
                }
            }
            const float iq = gl_rv::fast_rsqrt((sq0 + sq1) + kRmsEps) * kInvSqrt128;
            const float ik = gl_rv::fast_rsqrt((sk0 + sk1) + kRmsEps);
            auto *k_rep = (float *)kq_l1;
            auto *q_rep = (float *)(kq_l1 + 2048u);
            for (uint32_t kg = 0u; kg < 8u; ++kg) {
                float *kb = k_rep + kg * 64u;
                float *qb = q_rep + kg * 64u;
                const float *ks = fast_sv_qkv ? (const float *)(kGdnK + (kg * 8u + r_idx) * 64u)
                                              : ((const float *)(kGdnK + r_idx * 512u) + kg * 16u);
                const float *qs = fast_sv_qkv ? (const float *)(kGdnQ + (kg * 8u + r_idx) * 64u)
                                              : ((const float *)(kGdnQ + r_idx * 512u) + kg * 16u);
                for (uint32_t c0 = 0u; c0 < 16u; ++c0) {
                    const float kv = ks[c0] * ik;
                    const float qv = qs[c0] * iq;
                    kb[0u + c0] = kv; kb[16u + c0] = kv; kb[32u + c0] = kv; kb[48u + c0] = kv;
                    qb[0u + c0] = qv; qb[16u + c0] = qv; qb[32u + c0] = qv; qb[48u + c0] = qv;
                }
            }
            auto *v_rep = (float *)vr_l1;
            if (fast_sv_qkv) {
                for (uint32_t vb = 0u; vb < n_vb; ++vb) {
                    const uint32_t vs_s = vb >> 2;
                    const uint32_t sub4 = (vb & 3u) << 2;
                    const auto *vs_p = (const float *)(kGdnV + (vs_s * 8u + r_idx) * 64u) + sub4;
                    float *vb_p = v_rep + vb * 64u;
                    for (uint32_t rw = 0u; rw < 4u; ++rw) {
                        const float vv = vs_p[rw];
                        float *rp = vb_p + rw * 16u;
                        for (uint32_t c0 = 0u; c0 < 16u; ++c0) rp[c0] = vv;
                    }
                }
            } else {
                const auto *v_vec = (const float *)(kGdnV + r_idx * 256u);
                for (uint32_t vb = 0u; vb < n_vb; ++vb) {
                    float *vb_p = v_rep + vb * 64u;
                    for (uint32_t rw = 0u; rw < 4u; ++rw) {
                        const float vv = v_vec[vb * 4u + rw];
                        float *rp = vb_p + rw * 16u;
                        for (uint32_t c0 = 0u; c0 < 16u; ++c0) rp[c0] = vv;
                    }
                }
            }
            const float a_val = ab[r_idx * 64u + vh];
            const float b_val = ab[r_idx * 64u + 32u + vh];
            bet_bits = gl_rv::f32_bits(gl_rv::fast_sigmoid(b_val));
            dec_bits = gl_rv::f32_bits(gl_rv::fast_expf(nea * fast_softplus(a_val + dtb)));
        };

        // Kick off async DRAM read of row 0's S_buf (trid = 5) & overlap BRISC prep(0)!
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
        uint32_t wr_target[3]{};
        bool wr_pending[3]{false, false, false};
        noc0_read_chunked(c.dram_noc0, s_dram_for(0u), Q4_W_RING_ADDR, tot_sb, 5u, bank & 3u, rd_issued);
        uint32_t dec_bits[2]{}, bet_bits[2]{};
        prep_row(0u, kKqRep0, kVRep0, dec_bits[0], bet_bits[0]);

        if (seq_verify) {
            // SINGLE-SEQUENCE CAUSAL VERIFY: S stays 100% HOT IN L1 across all M steps!
            // 3-slot zero-copy ping-pong: SFPU reads slot[r%3], writes slot[(r+1)%3], BRISC overlaps prep(r+1), NOC1 snapshots -> gdn_rb_state[r]!
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while (!noc_id_idle(kNoc0, 5u)) {}
            FENCE();

            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t in_slot  = r % 3u;
                const uint32_t out_slot = (r + 1u) % 3u;
                const uint32_t in_s_l1  = Q4_W_RING_ADDR + in_slot * 0x6000u;
                const uint32_t out_s_l1 = Q4_W_RING_ADDR + out_slot * 0x6000u;
                const uint32_t pp = r & 1u;
                const uint32_t cur_kq = pp ? kKqRep1 : kKqRep0;
                const uint32_t cur_vr = pp ? kVRep1  : kVRep0;

                if (wr_pending[out_slot]) {
                    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_target[out_slot]) < 0) {}
                    wr_pending[out_slot] = false;
                }

                volatile Q4Mailbox &m = mb();
                m.cmd = Q4_WCMD_GDN_SFPU;
                m.num_strips = n_vb;
                m.num_sub = 1u;
                m.x_act_addr = cur_kq;
                m.w_base_l1 = in_s_l1;
                m.out_base_l1 = cur_vr;
                m.vec_src0 = dec_bits[pp];
                m.vec_src1 = bet_bits[pp];
                m.vec_out = out_s_l1;
                FENCE();
                const uint32_t seq = ++g_worker_seq;
                m.go = seq;
                FENCE();

                if (r + 1u < M) {
                    const uint32_t npp = pp ^ 1u;
                    prep_row(r + 1u, npp ? kKqRep1 : kKqRep0, npp ? kVRep1 : kVRep0, dec_bits[npp], bet_bits[npp]);
                }

                for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
                    while (m.done[wrk] != seq) { FENCE(); }
                }
                g_mvmul_cfg_key = 0xFFFFFFFFu;
                FENCE();

                constexpr uint32_t kMaxCh = 16384u;
                const uint32_t rb_dram = c.gdn_rb_state_base + r * c.gdn_slot_stride +
                                         L.sub_idx * Q4_GDN_LAYER_STATE_BANK + lh * Q4_GDN_HEAD_STATE_BYTES + v0 * 512u;
                for (uint32_t off = 0u; off < tot_sb; off += kMaxCh) {
                    const uint32_t ch = (tot_sb - off > kMaxCh) ? kMaxCh : (tot_sb - off);
                    noc1_write_nb(c.dram_noc1, rb_dram + off, out_s_l1 + off, ch, wr_issued, bank & 3u);
                }
                wr_target[out_slot] = wr_issued;
                wr_pending[out_slot] = true;

                const auto *v_rep = (const float *)cur_vr;
                float *o_dst = out_h + r * 128u + v0;
                for (uint32_t vb = 0u; vb < n_vb; ++vb) {
                    const float *vb_p = v_rep + vb * 64u;
                    o_dst[vb * 4u + 0u] = vb_p[0u];
                    o_dst[vb * 4u + 1u] = vb_p[16u];
                    o_dst[vb * 4u + 2u] = vb_p[32u];
                    o_dst[vb * 4u + 3u] = vb_p[48u];
                }
            }
            noc1_wait_writes(wr_issued);
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                const uint32_t cur_slot = r % 3u;
                const uint32_t cur_s_l1 = Q4_W_RING_ADDR + cur_slot * 0x6000u;
                const uint32_t pp = r & 1u;
                const uint32_t cur_kq = pp ? kKqRep1 : kKqRep0;
                const uint32_t cur_vr = pp ? kVRep1  : kVRep0;

                // Wait ONLY for current slot's own transaction ID (5 + cur_slot)!
                while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                while (!noc_id_idle(kNoc0, 5u + cur_slot)) {}
                FENCE();

                // Prefetch row r+1's S_buf on its OWN trid (5 + nxt_slot) overlapped with SFPU(r)!
                if (r + 1u < M) {
                    const uint32_t nxt_slot = (r + 1u) % 3u;
                    if (wr_pending[nxt_slot]) {
                        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_target[nxt_slot]) < 0) {}
                        wr_pending[nxt_slot] = false;
                    }
                    noc0_read_chunked(c.dram_noc0, s_dram_for(r + 1u), Q4_W_RING_ADDR + nxt_slot * 0x6000u,
                                      tot_sb, 5u + nxt_slot, bank & 3u, rd_issued);
                }

                // Launch SFPU(r) non-blocking, then overlap BRISC prep(r+1) while TRISC0/1/2 execute!
                volatile Q4Mailbox &m = mb();
                m.cmd = Q4_WCMD_GDN_SFPU;
                m.num_strips = n_vb;
                m.num_sub = 1u;
                m.x_act_addr = cur_kq;
                m.w_base_l1 = cur_s_l1;
                m.out_base_l1 = cur_vr;
                m.vec_src0 = dec_bits[pp];
                m.vec_src1 = bet_bits[pp];
                m.vec_out = 0u;
                FENCE();
                const uint32_t seq = ++g_worker_seq;
                m.go = seq;
                FENCE();

                if (r + 1u < M) {
                    const uint32_t npp = pp ^ 1u;
                    prep_row(r + 1u, npp ? kKqRep1 : kKqRep0, npp ? kVRep1 : kVRep0, dec_bits[npp], bet_bits[npp]);
                }

                for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
                    while (m.done[wrk] != seq) { FENCE(); }
                }
                g_mvmul_cfg_key = 0xFFFFFFFFu;
                FENCE();

                // Issue async writeback of cur_s_l1 while extracting o_dst[0..vn-1]!
                constexpr uint32_t kMaxCh = 16384u;
                const uint32_t s_dram = s_dram_for(r);
                for (uint32_t off = 0u; off < tot_sb; off += kMaxCh) {
                    const uint32_t ch = (tot_sb - off > kMaxCh) ? kMaxCh : (tot_sb - off);
                    noc1_write_nb(c.dram_noc1, s_dram + off, cur_s_l1 + off, ch, wr_issued, bank & 3u);
                }
                wr_target[cur_slot] = wr_issued;
                wr_pending[cur_slot] = true;

                const auto *v_rep = (const float *)cur_vr;
                float *o_dst = out_h + r * 128u + v0;
                for (uint32_t vb = 0u; vb < n_vb; ++vb) {
                    const float *vb_p = v_rep + vb * 64u;
                    o_dst[vb * 4u + 0u] = vb_p[0u];
                    o_dst[vb * 4u + 1u] = vb_p[16u];
                    o_dst[vb * 4u + 2u] = vb_p[32u];
                    o_dst[vb * 4u + 3u] = vb_p[48u];
                }
            }
            noc1_wait_writes(wr_issued);
        }

        // Deliver v-slice of out_h: r < r_mid_gdn -> vs==0, r >= r_mid_gdn -> vs==1 (2x parallel Step 4!)
        const uint32_t ldr0_coord = c.all_coords[rank - vs * 8u];
        const uint32_t ldr1_coord = c.all_coords[rank - vs * 8u + 8u];
        if (vs != 0u) {
            for (uint32_t r = 0u; r < r_mid_gdn; ++r) {
                noc0_write_nb(ldr0_coord, Q4_AUX_L1_ADDR + 0x0C00u + (r * 128u + v0) * 4u,
                              Q4_AUX_L1_ADDR + 0x0C00u + (r * 128u + v0) * 4u, vn * 4u);
            }
        }
        if (M > 1u && vs != 1u) {
            for (uint32_t r = r_mid_gdn; r < M; ++r) {
                noc0_write_nb(ldr1_coord, Q4_AUX_L1_ADDR + 0x0C00u + (r * 128u + v0) * 4u,
                              Q4_AUX_L1_ADDR + 0x0C00u + (r * 128u + v0) * 4u, vn * 4u);
            }
        }
        noc0_wait_writes();
    }
    sync_chip();
    const uint32_t tg2 = wall_clock();
    if (rank == 0u) g_sub_cyc[6] += (tg2 - tg1);

    // 4. 2x PARALLEL Head Norm + SFPU sigmul (vs==0 does r=0..r_mid-1, vs==1 does r=r_mid..M-1!)
    if (c.bank_sub < 12u) {
        const uint32_t vs = c.bank_sub % 3u;
        const bool active_s4 = (vs == 0u) || (M > 1u && vs == 1u);
        if (active_s4) {
            const uint32_t lh = c.bank_sub / 3u;
            const uint32_t vh = bank * 4u + lh;
            const uint32_t r_s = (vs == 0u) ? 0u : r_mid_gdn;
            const uint32_t r_e = (vs == 0u) ? r_mid_gdn : M;
            const uint32_t nr = r_e - r_s;
            const auto *gdn_norm = (const float *)(Q4_AUX_L1_ADDR + 0x0100u);
            const auto *out_h = (const float *)(Q4_AUX_L1_ADDR + 0x0C00u);
            auto *tx_bf16 = (uint16_t *)Q4_W_RING_ADDR;
            auto *oh_sc = (float *)(Q4_W_RING_ADDR + 0x2000u);
            for (uint32_t lr = 0u; lr < nr; ++lr) {
                const float *oh = out_h + (r_s + lr) * 128u;
                float *dst_r = oh_sc + lr * 128u;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (uint32_t d = 0u; d < 128u; d += 4u) {
                    s0 += oh[d + 0u] * oh[d + 0u];
                    s1 += oh[d + 1u] * oh[d + 1u];
                    s2 += oh[d + 2u] * oh[d + 2u];
                    s3 += oh[d + 3u] * oh[d + 3u];
                }
                const float ir = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInv128 + kRmsEps);
                for (uint32_t d = 0u; d < 128u; d += 4u) {
                    dst_r[d + 0u] = oh[d + 0u] * ir * gdn_norm[d + 0u];
                    dst_r[d + 1u] = oh[d + 1u] * ir * gdn_norm[d + 1u];
                    dst_r[d + 2u] = oh[d + 2u] * ir * gdn_norm[d + 2u];
                    dst_r[d + 3u] = oh[d + 3u] * ir * gdn_norm[d + 3u];
                }
            }
            FENCE();
            run_sfpu_sigmul(kGdnZ, Q4_W_RING_ADDR + 0x2000u, Q4_W_RING_ADDR + 0x2000u, nr * 2u);
            if (M == 1u) {
                const float *src_r = oh_sc;
                for (uint32_t t = 0u; t < 8u; ++t) {
                    uint16_t *dst = tx_bf16 + t * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        dst[k + 0u] = fast_f32_to_bf16(src_r[t * 16u + k + 0u]);
                        dst[k + 1u] = fast_f32_to_bf16(src_r[t * 16u + k + 1u]);
                        dst[k + 2u] = fast_f32_to_bf16(src_r[t * 16u + k + 2u]);
                        dst[k + 3u] = fast_f32_to_bf16(src_r[t * 16u + k + 3u]);
                    }
                }
                FENCE();
                noc0_write_sync(c.core0_noc0, Q4_X_ACT_ADDR + vh * 8u * 32u, Q4_W_RING_ADDR, 8u * 32u);
            } else {
                const uint32_t pad_end = (vs == 1u) ? num_rows : r_e;
                const uint32_t write_rows = pad_end - r_s;
                for (uint32_t t = 0u; t < 8u; ++t) {
                    uint16_t *tb = tx_bf16 + t * (write_rows * 16u);
                    for (uint32_t lr = 0u; lr < nr; ++lr) {
                        const float *src_r = oh_sc + lr * 128u + t * 16u;
                        uint16_t *dst = tb + lr * 16u;
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            dst[k + 0u] = fast_f32_to_bf16(src_r[k + 0u]);
                            dst[k + 1u] = fast_f32_to_bf16(src_r[k + 1u]);
                            dst[k + 2u] = fast_f32_to_bf16(src_r[k + 2u]);
                            dst[k + 3u] = fast_f32_to_bf16(src_r[k + 3u]);
                        }
                    }
                    for (uint32_t lr = nr; lr < write_rows; ++lr) {
                        auto *dst32 = (uint32_t *)(tb + lr * 16u);
                        for (uint32_t k = 0u; k < 8u; ++k) dst32[k] = 0u;
                    }
                    FENCE();
                    noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + (vh * 8u + t) * 256u + r_s * 32u,
                                  Q4_W_RING_ADDR + t * write_rows * 32u, write_rows * 32u);
                }
                noc0_wait_writes();
            }
        }
    }
    sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, 256u * x_tile_bytes);
    const uint32_t tg3 = wall_clock();
    if (rank == 0u) g_sub_cyc[7] += (tg3 - tg2);

    // 5. Balanced gdn.out ([2048, 4096], 16 spb, BFP8) -> gather & inject into X_HC!
    run_o_proj_balanced(L.mix_out_dram, M, num_rows, L.mix_out_fmt);
    if (rank == 0u) g_sub_cyc[8] += (wall_clock() - tg3);
}

// ---- Full Attention Layer (Pass C2b: Tensix FPU Q@K^T + P@V + 120-Core L1-to-L1 Split-KV + Overlapped Q/KV!) ----
[[gnu::noinline]] static void run_fa(const volatile Q4LayerDesc &L, uint32_t M, uint32_t num_rows) {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t x_tile_bytes = (num_rows == 1u) ? 32u : 256u;

    constexpr uint32_t kFaQ        = Q4_X_ACT_ADDR + 0x20000u; // 8 KiB: [M][256] FP32 (rank = qh = 0..15)
    constexpr uint32_t kFaGate     = Q4_X_ACT_ADDR + 0x22000u; // 8 KiB: [M][256] FP32 (rank = qh = 0..15)
    constexpr uint32_t kFaK        = Q4_X_ACT_ADDR + 0x24000u; // 8 KiB: [M][256] FP32 (rank = 16 + hk)
    constexpr uint32_t kFaV        = Q4_X_ACT_ADDR + 0x26000u; // 8 KiB: [M][256] FP32 (rank = 16 + hk)
    constexpr uint32_t kFaQGather  = Q4_X_ACT_ADDR + 0x28000u; // 64 KiB: [M][2 hk][16 tiles][8 rows][16 BF16]
    constexpr uint32_t kFaP        = Q4_X_ACT_ADDR + 0x38000u; // 1 KiB:  [4 tiles][8 rows][16 BF16]
    constexpr uint32_t kFaSplitBuf = Q4_W_RING_ADDR + 0x20000u; // 65 KiB: [60 splits][1088 B] on ranks 0..15

    // 1. Merged q(4096) + gate(4096) + k(512) + v(512) = 9216 (72 spb dense!) -> parallel L1-to-L1 scatter!
    const uint32_t tf0 = wall_clock();
    bool par_kv = (M > 1u);
    for (uint32_t r = 0u; r < M; ++r) {
        if ((cmd.pos[r] & 63u) == 0u) par_kv = false;
    }
    const uint32_t r_mid_fa = (M > 1u) ? ((M + 1u) >> 1) : 1u;
    uint32_t s0 = 0u, s1 = 0u;
    my_bank_range(72u, s0, s1); // Skip unused idx_qk (5 spb) in dense path!
    run_mvmul_range(c.dram_noc0, L.mix_proj_dram, s0, s1, Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.mix_proj_fmt),
                    L.mix_proj_fmt, num_rows);
    for (uint32_t i = 0u; i < (s1 - s0); ++i) {
        const uint32_t g = (s0 + i) * 8u + bank;
        const uint32_t off_in_h = (g & 15u) * 64u;
        if (g < 256u) {
            const uint32_t qh = g >> 4;
            const uint32_t c0 = c.all_coords[qh];
            const uint32_t c1 = c.all_coords[32u + qh];
            for (uint32_t r = 0u; r < M; ++r) {
                if (r < r_mid_fa) {
                    noc0_write_nb(c0, kFaQ + r * 1024u + off_in_h, Q4_LOCAL_OUT_ADDR + (i * num_rows + r) * 64u, 64u);
                } else {
                    noc0_write_nb(c1, kFaQ + (r - r_mid_fa) * 1024u + off_in_h,
                                  Q4_LOCAL_OUT_ADDR + (i * num_rows + r) * 64u, 64u);
                }
            }
        } else if (g < 512u) {
            const uint32_t dst_coord = c.all_coords[(g - 256u) >> 4];
            for (uint32_t r = 0u; r < M; ++r) {
                noc0_write_nb(dst_coord, kFaGate + r * 1024u + off_in_h,
                              Q4_LOCAL_OUT_ADDR + (i * num_rows + r) * 64u, 64u);
            }
        } else {
            const bool is_v = (g >= 544u);
            const uint32_t hk = is_v ? ((g - 544u) >> 4) : ((g - 512u) >> 4);
            const uint32_t dst_base = is_v ? kFaV : kFaK;
            if (par_kv) {
                for (uint32_t r = 0u; r < M; ++r) {
                    noc0_write_nb(c.all_coords[16u + hk * 8u + r], dst_base + off_in_h,
                                  Q4_LOCAL_OUT_ADDR + (i * num_rows + r) * 64u, 64u);
                }
            } else {
                const uint32_t dst_coord = c.all_coords[16u + hk];
                for (uint32_t r = 0u; r < M; ++r) {
                    noc0_write_nb(dst_coord, dst_base + r * 1024u + off_in_h,
                                  Q4_LOCAL_OUT_ADDR + (i * num_rows + r) * 64u, 64u);
                }
            }
        }
    }
    noc0_wait_writes();
    sync_chip();
    const uint32_t tf1 = wall_clock();
    if (rank == 0u) g_sub_cyc[9] += (tf1 - tf0);

    // 2. OVERLAPPED: 16-core parallel K/V norm+RoPE+GDDR6 write (ranks 16..31) + 32-core parallel Q (ranks 0..15 & 32..47)!
    if (par_kv && rank >= 16u && rank < 32u) {
        const uint32_t rel = rank - 16u;
        const uint32_t hk = rel >> 3;
        const uint32_t r = rel & 7u;
        if (r < M) {
            auto *kn_w = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
            auto *pt   = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
            const uint32_t slot = cmd.slot_id[r];
            const uint32_t pos = cmd.pos[r];
            const uint32_t lb = pos >> 6;
            const uint32_t tok = pos & 63u;
            uint32_t rdi = PHYS_RD32(kNoc0RdResp);
            noc0_read_chunked(ch0, L.mix_aux1_dram, Q4_AUX_L1_ADDR + 0x0000u, 1024u, 8u, bank & 3u, rdi);
            noc0_read_chunked(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * cmd.pt_stride_u16 * 2u,
                              Q4_AUX_L1_ADDR + 0x1000u, ((lb + 1u) * 2u + 15u) & ~15u, 8u, bank & 3u, rdi);
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rdi) < 0) {}
            while (!noc_id_idle(kNoc0, 8u)) {}
            FENCE();

            const uint32_t phys_blk = pt[lb];
            const uint32_t kv_bank = phys_blk & 7u;
            const uint32_t kv_local = phys_blk >> 3;
            const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];

            auto *kf = (float *)kFaK;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t d = 0u; d < 256u; d += 4u) {
                s0 += kf[d + 0u] * kf[d + 0u];
                s1 += kf[d + 1u] * kf[d + 1u];
                s2 += kf[d + 2u] * kf[d + 2u];
                s3 += kf[d + 3u] * kf[d + 3u];
            }
            const float ir = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInv256 + kRmsEps);
            for (uint32_t d = 0u; d < 256u; d += 4u) {
                kf[d + 0u] = kf[d + 0u] * ir * kn_w[d + 0u];
                kf[d + 1u] = kf[d + 1u] * ir * kn_w[d + 1u];
                kf[d + 2u] = kf[d + 2u] * ir * kn_w[d + 2u];
                kf[d + 3u] = kf[d + 3u] * ir * kn_w[d + 3u];
            }
            for (uint32_t d = 0u; d < 32u; ++d) {
                const float x1 = kf[d], x2 = kf[32u + d];
                const float cs = cmd.rope_cos[r][d], sn = cmd.rope_sin[r][d];
                kf[d] = x1 * cs - x2 * sn;
                kf[32u + d] = x2 * cs + x1 * sn;
            }
            const auto *vf = (const float *)kFaV;
            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            q4_kv_write_tok_bfp8_nb(dst_noc1, blk_base, hk, tok, kf, vf, Q4_AUX_L1_ADDR + 0x2000u, wr_issued, hk);
            noc1_wait_writes(wr_issued);
        }
    } else if (!par_kv && rank >= 16u && rank < 16u + Q4_FA_KV_HEADS) {
        const uint32_t hk = rank - 16u;
        auto *kn_w = (float *)(Q4_AUX_L1_ADDR + 0x0000u);      // 1 KiB
        auto *pt   = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);   // 4 KiB
        noc0_read_fast(ch0, L.mix_aux1_dram, Q4_AUX_L1_ADDR + 0x0000u, 1024u);

        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t slot = cmd.slot_id[r];
            const uint32_t pos = cmd.pos[r];
            const uint32_t lb = pos >> 6;
            const uint32_t tok = pos & 63u;
            noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * cmd.pt_stride_u16 * 2u,
                           Q4_AUX_L1_ADDR + 0x1000u, ((lb + 1u) * 2u + 15u) & ~15u);
            const uint32_t phys_blk = pt[lb];
            const uint32_t kv_bank = phys_blk & 7u;
            const uint32_t kv_local = phys_blk >> 3;
            const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
            const uint32_t dst_noc1 = c.dram_ch_noc1[kv_bank];

            uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
            // On first token of a KV block (tok==0), zero BOTH K and V (17,408 B each) so uninitialized BFP8 exp=255 never poisons SrcA!
            if (tok == 0u) {
                auto *zb = (uint32_t *)Q4_W_RING_ADDR;
                for (uint32_t zi = 0u; zi < 4096u; ++zi) zb[zi] = 0u;
                FENCE();
                const uint32_t k_dram0 = blk_base + hk * Q4_KV_HEAD_BYTES;
                const uint32_t v_dram0 = blk_base + (2u + hk) * Q4_KV_HEAD_BYTES;
                noc1_write_nb(dst_noc1, k_dram0, Q4_W_RING_ADDR, 16384u, wr_issued, hk);
                noc1_write_nb(dst_noc1, k_dram0 + 16384u, Q4_W_RING_ADDR, 1024u, wr_issued, hk);
                noc1_write_nb(dst_noc1, v_dram0, Q4_W_RING_ADDR, 16384u, wr_issued, hk);
                noc1_write_nb(dst_noc1, v_dram0 + 16384u, Q4_W_RING_ADDR, 1024u, wr_issued, hk);
                noc1_wait_writes(wr_issued);
            }

            auto *kf = (float *)(kFaK + r * 1024u);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t d = 0u; d < 256u; d += 4u) {
                s0 += kf[d + 0u] * kf[d + 0u];
                s1 += kf[d + 1u] * kf[d + 1u];
                s2 += kf[d + 2u] * kf[d + 2u];
                s3 += kf[d + 3u] * kf[d + 3u];
            }
            const float ir = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInv256 + kRmsEps);
            for (uint32_t d = 0u; d < 256u; d += 4u) {
                kf[d + 0u] = kf[d + 0u] * ir * kn_w[d + 0u];
                kf[d + 1u] = kf[d + 1u] * ir * kn_w[d + 1u];
                kf[d + 2u] = kf[d + 2u] * ir * kn_w[d + 2u];
                kf[d + 3u] = kf[d + 3u] * ir * kn_w[d + 3u];
            }
            for (uint32_t d = 0u; d < 32u; ++d) {
                const float x1 = kf[d], x2 = kf[32u + d];
                const float cs = cmd.rope_cos[r][d], sn = cmd.rope_sin[r][d];
                kf[d] = x1 * cs - x2 * sn;
                kf[32u + d] = x2 * cs + x1 * sn;
            }
            const auto *vf = (const float *)(kFaV + r * 1024u);
            q4_kv_write_tok_bfp8_nb(dst_noc1, blk_base, hk, tok, kf, vf, Q4_AUX_L1_ADDR + 0x2000u, wr_issued, hk);
            noc1_wait_writes(wr_issued);
        }
    } else if (rank < Q4_FA_Q_HEADS || (M > 1u && rank >= 32u && rank < 32u + Q4_FA_Q_HEADS)) {
        const bool hi_half = (rank >= 32u);
        const uint32_t qh = hi_half ? (rank - 32u) : rank;
        const uint32_t hk = qh >> 3;
        const uint32_t g  = qh & 7u;
        const uint32_t r_s = hi_half ? r_mid_fa : 0u;
        const uint32_t r_e = hi_half ? M : r_mid_fa;
        auto *qn_w = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
        auto *q_tx = (uint16_t *)(Q4_AUX_L1_ADDR + 0x0800u); // 512 B
        noc0_read_fast(ch0, L.mix_aux0_dram, Q4_AUX_L1_ADDR + 0x0000u, 1024u);
        for (uint32_t r = r_s; r < r_e; ++r) {
            auto *q_f = (float *)(kFaQ + (r - r_s) * 1024u);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t d = 0u; d < 256u; d += 4u) {
                s0 += q_f[d + 0u] * q_f[d + 0u];
                s1 += q_f[d + 1u] * q_f[d + 1u];
                s2 += q_f[d + 2u] * q_f[d + 2u];
                s3 += q_f[d + 3u] * q_f[d + 3u];
            }
            const float ir = gl_rv::fast_rsqrt(((s0 + s1) + (s2 + s3)) * kInv256 + kRmsEps);
            for (uint32_t d = 0u; d < 256u; d += 4u) {
                q_f[d + 0u] = q_f[d + 0u] * ir * qn_w[d + 0u];
                q_f[d + 1u] = q_f[d + 1u] * ir * qn_w[d + 1u];
                q_f[d + 2u] = q_f[d + 2u] * ir * qn_w[d + 2u];
                q_f[d + 3u] = q_f[d + 3u] * ir * qn_w[d + 3u];
            }
            for (uint32_t d = 0u; d < 32u; ++d) {
                const float x1 = q_f[d], x2 = q_f[32u + d];
                const float cs = cmd.rope_cos[r][d], sn = cmd.rope_sin[r][d];
                q_f[d] = x1 * cs - x2 * sn;
                q_f[32u + d] = x2 * cs + x1 * sn;
            }
            for (uint32_t d = 0u; d < 256u; d += 4u) {
                q_tx[d + 0u] = fast_f32_to_bf16(q_f[d + 0u]);
                q_tx[d + 1u] = fast_f32_to_bf16(q_f[d + 1u]);
                q_tx[d + 2u] = fast_f32_to_bf16(q_f[d + 2u]);
                q_tx[d + 3u] = fast_f32_to_bf16(q_f[d + 3u]);
            }
            FENCE();
            const uint32_t dst_q = kFaQGather + r * 8192u + hk * 4096u + g * 32u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                noc0_write_nb(c.core0_noc0, dst_q + t * 256u, Q4_AUX_L1_ADDR + 0x0800u + t * 32u, 32u);
            }
            noc0_wait_writes();
        }
    }
    sync_chip_mcast_dual(kFaQGather, kFaQGather, M * 8192u);
    const uint32_t tf2 = wall_clock();
    if (rank == 0u) g_sub_cyc[10] += (tf2 - tf1);

    // 3. PARALLEL-M Tensix FPU FlashAttention (Q@K^T + P@V) across up to 120 cores in ONE SINGLE BARRIER!
    auto *tx_bf16 = (uint16_t *)(Q4_W_RING_ADDR + 0x10000u);
    if (rank < Q4_FA_Q_HEADS && M < num_rows) {
        for (uint32_t r = M; r < num_rows; ++r) {
            for (uint32_t t = 0u; t < 16u; ++t) {
                uint16_t *dst = tx_bf16 + t * (x_tile_bytes >> 1) + r * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
            }
        }
    }
    uint32_t max_n_blks = 1u;
    for (uint32_t r = 0u; r < M; ++r) {
        const uint32_t nb = (cmd.seq_len[r] + 63u) >> 6;
        if (nb > max_n_blks) max_n_blks = nb;
    }
    const uint32_t max_sp_per_row = 60u / M;
    const uint32_t n_split = (max_n_blks < max_sp_per_row) ? max_n_blks : max_sp_per_row;
    const uint32_t per_row_workers = 2u * n_split;

    if (rank < M * per_row_workers) {
        const uint32_t r = rank / per_row_workers;
        const uint32_t rem = rank - r * per_row_workers;
        const uint32_t hk = rem & 1u;
        const uint32_t sp = rem >> 1;
        const uint32_t slot = cmd.slot_id[r];
        const uint32_t seq = cmd.seq_len[r];
        const uint32_t n_blks = (seq + 63u) >> 6;
        const uint32_t n_sp_r = (n_blks < n_split) ? n_blks : n_split;

        if (sp < n_sp_r) {
            auto *o_acc = (float *)(Q4_AUX_L1_ADDR + 0x0000u);   // 8 * 256 floats = 8 KiB
            auto *pt    = (uint16_t *)(Q4_AUX_L1_ADDR + 0x2000u); // 4 KiB
            noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_PAGE_TABLE + slot * cmd.pt_stride_u16 * 2u,
                           Q4_AUX_L1_ADDR + 0x2000u, ((n_blks * 2u + 15u) & ~15u));

            // 32-wide Hardware SFPU FA Softmax (mode=7, R_sc=8) + 1-pass SFPU FA OAcc (mode=8, n_blk=2, n_sub=16)!
            constexpr uint32_t kFaSfpuSt = Q4_AUX_L1_ADDR + 0x3000u; // m(+0), l(+0x1000), alpha(+0x2000) <= 21 KiB
            auto *mbc = (float *)(kFaSfpuSt + 0x0000u);
            auto *lbc = (float *)(kFaSfpuSt + 0x1000u);
            for (uint32_t i = 0u; i < 128u; ++i) { mbc[i] = -1e30f; lbc[i] = 0.0f; }
            auto *o32 = (uint32_t *)(Q4_AUX_L1_ADDR + 0x0000u);
            for (uint32_t i = 0u; i < 2048u; ++i) o32[i] = 0u;
            FENCE();

            for (uint32_t lb = sp; lb < n_blks; lb += n_sp_r) {
                const uint32_t nt = ((lb + 1u) * 64u <= seq) ? 64u : (seq - lb * 64u);
                const uint32_t n_ks = (nt + 15u) >> 4;
                const uint32_t phys_blk = pt[lb];
                const uint32_t kv_bank = phys_blk & 7u;
                const uint32_t kv_local = phys_blk >> 3;
                const uint32_t blk_base = c.kv_dram_base + kv_local * c.kv_block_stride + L.kv_layer_stride;
                const uint32_t src_noc0 = c.dram_ch_noc0[kv_bank];

                run_mvmul_range(src_noc0, blk_base + hk * Q4_KV_HEAD_BYTES, 0u, n_ks, 16u, 4352u,
                                Q4_WFMT_BFP8, 8u, kFaQGather + r * 8192u + hk * 4096u, Q4_LOCAL_OUT_ADDR);

                if (nt < 64u) {
                    auto *s_out = (float *)Q4_LOCAL_OUT_ADDR;
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const uint32_t lim_k = (ks < n_ks) ? ((ks * 16u + 16u <= nt) ? 16u : (nt - ks * 16u)) : 0u;
                        if (lim_k < 16u) {
                            for (uint32_t g = 0u; g < 8u; ++g) {
                                float *sp_row = s_out + (ks * 8u + g) * 16u;
                                for (uint32_t kr = lim_k; kr < 16u; ++kr) sp_row[kr] = -1e30f;
                            }
                        }
                    }
                    FENCE();
                }
                run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kFaSfpuSt, kFaP, 8u, 7u, 4u);

                run_mvmul_range(src_noc0, blk_base + (2u + hk) * Q4_KV_HEAD_BYTES, 0u, 16u, 4u, 1088u,
                                Q4_WFMT_BFP8_NT, 8u, kFaP, Q4_LOCAL_OUT_ADDR);
                run_sfpu_sigmul(Q4_LOCAL_OUT_ADDR, kFaSfpuSt + 0x2000u, Q4_AUX_L1_ADDR + 0x0000u, 2u, 8u, 16u);
            }

            float m_val[8], l_val[8];
            for (uint32_t g = 0u; g < 8u; ++g) {
                m_val[g] = mbc[g * 16u];
                l_val[g] = lbc[g * 16u];
            }
            for (uint32_t g = 0u; g < 8u; ++g) {
                float *pg = (float *)(Q4_AUX_L1_ADDR + 0x3000u + g * 1040u);
                pg[0] = m_val[g];
                pg[1] = l_val[g];
                pg[2] = 0.0f;
                pg[3] = 0.0f;
                for (uint32_t ds = 0u; ds < 16u; ++ds) {
                    const float *src = o_acc + (ds * 8u + g) * 16u;
                    float *dst = pg + 4u + ds * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k];
                }
                FENCE();
                noc0_write_nb(c.all_coords[hk * 8u + g], kFaSplitBuf + (r * n_split + sp) * 1088u,
                              Q4_AUX_L1_ADDR + 0x3000u + g * 1040u, 1040u);
            }
            noc0_wait_writes();
        }
    }
    sync_chip();

    // 3d. 16 Q-head owners merge all M rows, batch SFPU sigmoid(gate)*(o*inv_l), pack tx_bf16 & write ONCE!
    if (rank < Q4_FA_Q_HEADS) {
        auto *o_sc_all = (float *)(Q4_W_RING_ADDR + 0x12000u); // M * 1,024 B <= 8 KiB (0x12000..0x14000)
        for (uint32_t r = 0u; r < M; ++r) {
            const uint32_t n_blks = (cmd.seq_len[r] + 63u) >> 6;
            const uint32_t n_sp_r = (n_blks < n_split) ? n_blks : n_split;
            float *o_sc = o_sc_all + r * 256u;
            const uint32_t r_base = kFaSplitBuf + r * n_split * 1088u;
            if (n_sp_r == 1u) {
                const auto *p0 = (const float *)r_base;
                const float inv_l = (p0[1] > 0.0f) ? gl_rv::fast_rcp(p0[1]) : 0.0f;
                for (uint32_t d = 0u; d < 256u; ++d) o_sc[d] = p0[4u + d] * inv_l;
            } else {
                float m_all = -1e30f;
                for (uint32_t sp = 0u; sp < n_sp_r; ++sp) {
                    const float ms = ((const float *)(r_base + sp * 1088u))[0];
                    if (ms > m_all) m_all = ms;
                }
                float l_all = 0.0f;
                for (uint32_t d = 0u; d < 256u; ++d) o_sc[d] = 0.0f;
                for (uint32_t sp = 0u; sp < n_sp_r; ++sp) {
                    const auto *ps = (const float *)(r_base + sp * 1088u);
                    const float w = gl_rv::fast_expf(ps[0] - m_all);
                    l_all += ps[1] * w;
                    for (uint32_t d = 0u; d < 256u; ++d) o_sc[d] += ps[4u + d] * w;
                }
                const float inv_l = (l_all > 0.0f) ? gl_rv::fast_rcp(l_all) : 0.0f;
                for (uint32_t d = 0u; d < 256u; ++d) o_sc[d] *= inv_l;
            }
        }
        FENCE();
        // Run SFPU sigmul in chunks of <= 4 rows (16 blocks = 64 Dst rows max per call!)
        for (uint32_t r0 = 0u; r0 < M; r0 += 4u) {
            const uint32_t nr = (M - r0 < 4u) ? (M - r0) : 4u;
            run_sfpu_sigmul(kFaGate + r0 * 1024u, Q4_W_RING_ADDR + 0x12000u + r0 * 1024u,
                            Q4_W_RING_ADDR + 0x12000u + r0 * 1024u, nr * 4u);
        }
        for (uint32_t r = 0u; r < M; ++r) {
            const float *o_sc = o_sc_all + r * 256u;
            for (uint32_t t = 0u; t < 16u; ++t) {
                uint16_t *dst = tx_bf16 + t * (x_tile_bytes >> 1) + r * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    dst[k + 0u] = fast_f32_to_bf16(o_sc[t * 16u + k + 0u]);
                    dst[k + 1u] = fast_f32_to_bf16(o_sc[t * 16u + k + 1u]);
                    dst[k + 2u] = fast_f32_to_bf16(o_sc[t * 16u + k + 2u]);
                    dst[k + 3u] = fast_f32_to_bf16(o_sc[t * 16u + k + 3u]);
                }
            }
        }
        FENCE();
        noc0_write_sync(c.core0_noc0, Q4_X_ACT_ADDR + rank * 16u * x_tile_bytes, Q4_W_RING_ADDR + 0x10000u,
                        16u * x_tile_bytes);
    }
    sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, 256u * x_tile_bytes);
    const uint32_t tf3 = wall_clock();
    if (rank == 0u) g_sub_cyc[11] += (tf3 - tf2);

    // 4. Balanced fa.o ([2048, 4096], 16 spb, BFP8) -> gather & inject into X_HC!
    run_o_proj_balanced(L.mix_out_dram, M, num_rows, L.mix_out_fmt);
    if (rank == 0u) g_sub_cyc[12] += (wall_clock() - tf3);
}

// ---- MoE Layer (exact match to cpu_ref.py:119-140: BF16 router + 8 GPTQ BFP4 routed + 1 BFP8 shared!) ----
struct alignas(16) MoeRouteBcast {
    uint32_t exp_id[Q4_TOP_K];
    float exp_w[Q4_TOP_K];
    float shared_gate;
    uint32_t pad[3];
};

struct alignas(16) MoeBatchBcast {
    uint16_t exp_id[Q4_MAX_M][Q4_TOP_K];
    float exp_w[Q4_MAX_M][Q4_TOP_K];
    float shared_gate[Q4_MAX_M];
    uint16_t multi_eid[32];
    uint8_t multi_mask[32];
    uint16_t solo_eid[64];
    uint8_t solo_row[64];
    uint32_t n_multi;
    uint32_t n_solo;
    uint32_t pad[2];
};

[[gnu::noinline]] static void run_moe(const volatile Q4LayerDesc &L, uint32_t M, uint32_t num_rows,
                                      uint32_t &cyc_gu, uint32_t &cyc_dn) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t x_tile_bytes = (num_rows == 1u) ? 32u : 256u;

    // 1. 64-core split-K Router with ZERO-EXTRA-SYNC 16-core local reduce + 8-core shared_gate!
    //    Input mixed[128][num_rows][16] BF16 stays IN PLACE at Q4_X_ACT_ADDR (0..32 KiB) untouched!
    const uint32_t t0 = wall_clock();
    constexpr uint32_t kRtrPart     = Q4_X_ACT_ADDR + 0x30000u;   // 4 * 512 B = 2 KiB on each leader
    constexpr uint32_t kRtrFlag     = Q4_SYNC_ARR_ADDR + 0x0400u; // 4 * 16 B dedicated local-epoch arrival flags!
    constexpr uint32_t kRtrSum      = Q4_X_ACT_ADDR + 0x32000u;   // M==1: 16 * 64 B = 1 KiB on Core 0; M>=2: kRtrRow on rank 0..M-1
    constexpr uint32_t kRtrRowFlag  = Q4_SYNC_ARR_ADDR + 0x0440u; // 16 * 16 B row-ready flags on rank 0..M-1
    constexpr uint32_t kRtrRouteBuf = Q4_X_ACT_ADDR + 0x33000u;   // 8 * 64 B per-row top-8 route results on Core 0
    constexpr uint32_t kDnHelpFlag  = Q4_SYNC_ARR_ADDR + 0x0540u; // 14 * 16 B ds=15 helper flags on bank_sub==14
    struct MoeRowRoute { uint16_t exp_id[Q4_TOP_K]; float exp_w[Q4_TOP_K]; }; // 48 B
    const uint32_t s_bytes = num_rows * 64u;
    const uint32_t lep = ++g_local_ep;
    const uint32_t lep_rtr = ++g_local_ep;
    if (c.bank_sub < 8u) {
        const uint32_t s = c.bank_sub >> 2;
        const uint32_t kc = c.bank_sub & 3u;
        const uint32_t g = s * 8u + bank;
        constexpr uint32_t kRtrChunkBytes = 32u * 512u; // 16 KiB
        run_mvmul_range(c.dram_noc0, L.moe_router_dram + s * (Q4_DIM * 32u) + kc * kRtrChunkBytes, 0u, 1u, 32u,
                        kRtrChunkBytes, Q4_WFMT_BF16_T, num_rows, Q4_X_ACT_ADDR + kc * 32u * x_tile_bytes);
        if (kc > 0u) {
            const uint32_t ldr_coord = c.all_coords[(s * 4u) * 8u + bank];
            noc0_write_sync(ldr_coord, kRtrPart + kc * s_bytes, Q4_LOCAL_OUT_ADDR, s_bytes);
            auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
            fl[0] = lep; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
            FENCE();
            noc0_write_sync(ldr_coord, kRtrFlag + kc * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
        } else {
            for (uint32_t kci = 1u; kci < 4u; ++kci) {
                volatile uint32_t *arr = (volatile uint32_t *)(kRtrFlag + kci * 16u);
                while (*arr < lep) { FENCE(); }
            }
            auto *p0_all = (float *)Q4_LOCAL_OUT_ADDR;
            const auto *p1_all = (const float *)(kRtrPart + 1u * s_bytes);
            const auto *p2_all = (const float *)(kRtrPart + 2u * s_bytes);
            const auto *p3_all = (const float *)(kRtrPart + 3u * s_bytes);
            for (uint32_t r = 0u; r < M; ++r) {
                float *p0 = p0_all + r * 16u;
                const float *p1 = p1_all + r * 16u;
                const float *p2 = p2_all + r * 16u;
                const float *p3 = p3_all + r * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) p0[k] = (p0[k] + p1[k]) + (p2[k] + p3[k]);
            }
            FENCE();
            if (M == 1u) {
                noc0_write_sync(c.core0_noc0, kRtrSum + g * s_bytes, Q4_LOCAL_OUT_ADDR, s_bytes);
            } else {
                for (uint32_t r = 0u; r < M; ++r) {
                    if (rank == r) {
                        copy_u32(kRtrSum + g * 64u, Q4_LOCAL_OUT_ADDR + r * 64u, 16u);
                    } else {
                        noc0_write_nb(c.all_coords[r], kRtrSum + g * 64u, Q4_LOCAL_OUT_ADDR + r * 64u, 64u);
                    }
                }
                noc0_wait_writes();
                auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
                fl[0] = lep_rtr; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
                FENCE();
                for (uint32_t r = 0u; r < M; ++r) {
                    if (rank == r) {
                        *(volatile uint32_t *)(kRtrRowFlag + g * 16u) = lep_rtr;
                    } else {
                        noc0_write_nb(c.all_coords[r], kRtrRowFlag + g * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
                    }
                }
                noc0_wait_writes();
            }
        }
    } else if (c.bank_sub >= 8u && c.bank_sub < 12u) {
        const uint32_t sg_w = c.bank_sub - 8u;
        const uint32_t r0 = (M > 1u) ? (sg_w * 2u) : 0u;
        const uint32_t r1 = (M > 1u) ? ((r0 + 2u < M) ? (r0 + 2u) : M) : ((sg_w == 0u) ? 1u : 0u);
        if (r0 < r1) {
            auto *sgw = (float *)Q4_W_RING_ADDR;
            noc0_read_fast(c.dram_noc0, L.moe_shared_gate_dram, Q4_W_RING_ADDR, Q4_DIM_SPB * 64u);
            auto *sgo = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
            for (uint32_t r = r0; r < r1; ++r) {
                float acc = 0.0f;
                for (uint32_t ls = 0u; ls < Q4_DIM_SPB; ++ls) {
                    const uint32_t t = ls * 8u + bank;
                    const auto *xt = (const uint16_t *)(Q4_X_ACT_ADDR + t * x_tile_bytes + r * 32u);
                    const float *wt = sgw + ls * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        acc += (gl_rv::bf16_to_f32(xt[k + 0u]) * wt[k + 0u] + gl_rv::bf16_to_f32(xt[k + 1u]) * wt[k + 1u]) +
                               (gl_rv::bf16_to_f32(xt[k + 2u]) * wt[k + 2u] + gl_rv::bf16_to_f32(xt[k + 3u]) * wt[k + 3u]);
                    }
                }
                sgo[r - r0] = acc;
            }
            FENCE();
            noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + (bank * 4u + sg_w) * 16u, Q4_AUX_L1_ADDR + 0x5000u, 16u);
        }
    }
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t dn_n = ds1 - ds0;
    auto *mo_acc = (float *)Q4_AUX_L1_ADDR;
    for (uint32_t i = 0u; i < dn_n * num_rows * 16u; ++i) mo_acc[i] = 0.0f;

    if (M == 1u) {
        // Fast M==1 single-token MoE path (unchanged!)
        sync_chip_then_root([&]() {
            const auto *rsum = (const float *)kRtrSum;
            uint32_t top_id[Q4_TOP_K];
            float top_val[Q4_TOP_K];
            for (uint32_t k = 0u; k < Q4_TOP_K; ++k) { top_id[k] = 0u; top_val[k] = -1e30f; }
            float min_top = -1e30f;
            uint32_t min_pos = 0u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                const float *gp = rsum + g * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float v = gp[k];
                    if (v > min_top) {
                        top_val[min_pos] = v;
                        top_id[min_pos] = g * 16u + k;
                        min_top = top_val[0];
                        min_pos = 0u;
                        for (uint32_t j = 1u; j < Q4_TOP_K; ++j) {
                            if (top_val[j] < min_top) { min_top = top_val[j]; min_pos = j; }
                        }
                    }
                }
            }
            float mx = top_val[0];
            for (uint32_t k = 1u; k < Q4_TOP_K; ++k) if (top_val[k] > mx) mx = top_val[k];
            auto *rb = (MoeRouteBcast *)kBcastAb;
            float wsum = 0.0f;
            for (uint32_t k = 0u; k < Q4_TOP_K; ++k) {
                const float p = gl_rv::fast_expf(top_val[k] - mx);
                rb->exp_id[k] = top_id[k];
                rb->exp_w[k] = p;
                wsum += p;
            }
            const float inv_w = (wsum > 0.0f) ? gl_rv::fast_rcp(wsum) : 0.0f;
            for (uint32_t k = 0u; k < Q4_TOP_K; ++k) rb->exp_w[k] *= inv_w;
            float sg_tot = 0.0f;
            for (uint32_t b = 0u; b < 8u; ++b) sg_tot += ((const float *)(Q4_REDUCE_BUF_ADDR + b * 64u))[0];
            rb->shared_gate = fast_sigmoid_bf16(sg_tot);
            FENCE();
            noc0_mcast_all(kBcastAb, kBcastAb, sizeof(MoeRouteBcast));
        });
        const uint32_t tm1 = wall_clock();
        if (rank == 0u) g_sub_cyc[13] += (tm1 - t0);

        const auto *rb = (const MoeRouteBcast *)kBcastAb;
        uint32_t p0 = 0u, p1 = 0u;
        my_bank_range(36u, p0, p1);
        constexpr uint32_t kExpHBase = Q4_X_ACT_ADDR + 0x4000u;
        auto *tx_h = (uint16_t *)(Q4_AUX_L1_ADDR + 0x2000u);
        uint32_t tx_idx = 0u;

        uint32_t r_dram[8];
        uint32_t r_p[4];
        uint32_t n_rp = 0u;
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t e_slot = p >> 2;
            if (e_slot < Q4_TOP_K) {
                const uint32_t lp = p & 3u;
                const uint32_t eid = rb->exp_id[e_slot];
                const uint32_t base = L.moe_exp_gu_dram + eid * L.moe_exp_gu_stride + (lp * 2u) * (Q4_DIM * 9u);
                r_dram[n_rp * 2u + 0u] = base;
                r_dram[n_rp * 2u + 1u] = base + Q4_DIM * 9u;
                r_p[n_rp] = p;
                ++n_rp;
            }
        }
        if (n_rp > 0u) {
            run_mvmul_list(c.dram_noc0, r_dram, 0u, n_rp * 2u, Q4_DIM >> 4, Q4_DIM * 9u, Q4_WFMT_BFP4_NT, 1u,
                           Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 2u);
            for (uint32_t j = 0u; j < n_rp; ++j) {
                const uint32_t p = r_p[j];
                const uint32_t e_slot = p >> 2;
                const uint32_t gp = (p & 3u) * 8u + bank;
                const auto *g_out = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 0u) * 64u);
                const auto *u_out = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 1u) * 64u);
                uint16_t *dst = tx_h + tx_idx * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dst[k] = gl_rv::f32_to_bf16(g_out[k] * u_out[k]);
                }
                FENCE();
                noc0_write_nb(c.core0_noc0, kExpHBase + e_slot * 1024u + gp * 32u,
                              Q4_AUX_L1_ADDR + 0x2000u + tx_idx * 32u, 32u);
                ++tx_idx;
            }
        }
        uint32_t sh_p0 = (p0 > 32u) ? p0 : 32u;
        if (sh_p0 < p1) {
            const uint32_t n_sp = p1 - sh_p0;
            const uint32_t lp0 = sh_p0 & 3u;
            run_mvmul_range(c.dram_noc0, L.moe_shared_gu_dram, lp0 * 2u, (lp0 + n_sp) * 2u,
                            Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.shared_fmt), L.shared_fmt, 1u, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 2u);
            for (uint32_t j = 0u; j < n_sp; ++j) {
                const uint32_t gp = (lp0 + j) * 8u + bank;
                const auto *g_out = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 0u) * 64u);
                const auto *u_out = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 1u) * 64u);
                uint16_t *dst = tx_h + tx_idx * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    dst[k] = gl_rv::f32_to_bf16(g_out[k] * u_out[k]);
                }
                FENCE();
                noc0_write_nb(c.core0_noc0, kExpHBase + 8u * 1024u + gp * 32u,
                              Q4_AUX_L1_ADDR + 0x2000u + tx_idx * 32u, 32u);
                ++tx_idx;
            }
        }
        noc0_wait_writes();
        sync_chip_then_root([&]() {
            noc0_mcast_all(kExpHBase, kExpHBase, 9u * 1024u);
        });
        const uint32_t t1 = wall_clock();
        if (rank == 0u) { cyc_gu += (t1 - t0); g_sub_cyc[14] += (t1 - tm1); }

        {
            const bool bal_dn = (c.bank_workers == 15u);
            const uint32_t lep_dn = ++g_local_ep;
            constexpr uint32_t kDnHelpBuf = Q4_W_RING_ADDR + 0x40000u; // 8 * 64 B = 512 B on bank_sub==14
            uint32_t dn_dram[16];
            auto *dn_xlist = (uint32_t *)(Q4_AUX_L1_ADDR + 0x5400u);
            uint32_t idx = 0u;
            const uint32_t loc_n = (bal_dn && c.bank_sub == 14u) ? 1u : dn_n;
            for (uint32_t e_slot = 0u; e_slot < Q4_TOP_K; ++e_slot) {
                const uint32_t eid = rb->exp_id[e_slot];
                const uint32_t ebase = L.moe_exp_dn_dram + eid * L.moe_exp_dn_stride;
                const uint32_t ex = kExpHBase + e_slot * 1024u;
                for (uint32_t i = 0u; i < loc_n; ++i) {
                    dn_dram[idx] = ebase + (ds0 + i) * (Q4_MOE_INTER * 9u);
                    dn_xlist[idx] = ex;
                    ++idx;
                }
            }
            const bool is_helper = (bal_dn && c.bank_sub < Q4_TOP_K);
            if (is_helper) {
                const uint32_t es_h = c.bank_sub;
                const uint32_t eid = rb->exp_id[es_h];
                dn_dram[idx] = L.moe_exp_dn_dram + eid * L.moe_exp_dn_stride + 15u * (Q4_MOE_INTER * 9u);
                dn_xlist[idx] = kExpHBase + es_h * 1024u;
                ++idx;
            }
            FENCE();
            run_mvmul_list(c.dram_noc0, dn_dram, Q4_AUX_L1_ADDR + 0x5400u, idx, Q4_MOE_INTER >> 4,
                           Q4_MOE_INTER * 9u, Q4_WFMT_BFP4_NT, 1u);
            const auto *dout = (const float *)Q4_LOCAL_OUT_ADDR;
            if (is_helper) {
                const uint32_t es_h = c.bank_sub;
                const float wt = rb->exp_w[es_h];
                const float *src = dout + Q4_TOP_K * 16u;
                auto *tx_p = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
                for (uint32_t k = 0u; k < 16u; ++k) {
                    float p = wt * src[k];
                    asm volatile("" : "+f"(p));
                    tx_p[k] = p;
                }
                FENCE();
                const uint32_t tgt14 = c.all_coords[14u * 8u + bank];
                noc0_write_sync(tgt14, kDnHelpBuf + es_h * 64u, Q4_AUX_L1_ADDR + 0x5000u, 64u);
                auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
                fl[0] = lep_dn; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
                FENCE();
                noc0_write_sync(tgt14, kDnHelpFlag + es_h * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
            }
            for (uint32_t e_slot = 0u; e_slot < Q4_TOP_K; ++e_slot) {
                const float wt = rb->exp_w[e_slot];
                for (uint32_t i = 0u; i < loc_n; ++i) {
                    float *acc = mo_acc + i * 16u;
                    const float *src = dout + (e_slot * loc_n + i) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        float p = wt * src[k];
                        asm volatile("" : "+f"(p));
                        acc[k] += p;
                    }
                }
            }
            if (bal_dn && c.bank_sub == 14u) {
                for (uint32_t es_h = 0u; es_h < Q4_TOP_K; ++es_h) {
                    volatile uint32_t *arr = (volatile uint32_t *)(kDnHelpFlag + es_h * 16u);
                    while (*arr < lep_dn) { FENCE(); }
                }
                float *acc1 = mo_acc + 16u;
                for (uint32_t es_h = 0u; es_h < Q4_TOP_K; ++es_h) {
                    const float *src = (const float *)(kDnHelpBuf + es_h * 64u);
                    for (uint32_t k = 0u; k < 16u; ++k) acc1[k] += src[k];
                }
            }
            run_mvmul_range(c.dram_noc0, L.moe_shared_dn_dram, ds0, ds1, Q4_MOE_INTER >> 4,
                            Q4_MOE_INTER * wfmt_mul(L.shared_fmt), L.shared_fmt, 1u, kExpHBase + 8u * 1024u);
            const float swt = rb->shared_gate;
            for (uint32_t i = 0u; i < dn_n; ++i) {
                float *acc = mo_acc + i * 16u;
                const float *src = dout + i * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    float p = swt * src[k];
                    asm volatile("" : "+f"(p));
                    acc[k] += p;
                }
            }
        }
        const uint32_t t2 = wall_clock();
        if (rank == 0u) cyc_dn += (t2 - t1);
    } else {
        // EXPERT-COALESCED BATCHED MoE (M = 2..8):
        //   - ZERO kRowX copy: solo GU runs num_rows=8 straight from Q4_X_ACT_ADDR and extracts only row r0!
        //   - 8-core PARALLEL top-8 + softmax routing (1 core per batch row)!
        //   - Balanced ds=15 helper split across all 15 bank cores for multi_dn AND solo_dn!
        constexpr uint32_t kExpH0      = Q4_W_RING_ADDR + 0x50000u; // 128 KiB ping buffer 0 (up to 16 multi or 64 solo!)
        constexpr uint32_t kExpH1      = Q4_W_RING_ADDR + 0x70000u; // 128 KiB ping buffer 1 (ends +0x90000 < 0xA8000!)
        constexpr uint32_t kBatchBcast = Q4_X_ACT_ADDR + 0x38000u; // MoeBatchBcast (~720 B)
        constexpr uint32_t kSlotAccBuf = Q4_W_RING_ADDR + 0x40000u; // [M][9][dn_n][16] F32 (<= 9 KiB) for bit-exact B=1==B=8 order!
        auto *slot_acc = (float *)kSlotAccBuf;
        uint32_t exp_ping = 0u;
        const bool bal_dn = (c.bank_workers == 15u);

        // Parallel per-row top-8 + softmax on rank 0..M-1 (1 core per batch row -> 8x speedup!)
        if (rank < M) {
            for (uint32_t g = 0u; g < 16u; ++g) {
                volatile uint32_t *arr = (volatile uint32_t *)(kRtrRowFlag + g * 16u);
                while (*arr < lep_rtr) { FENCE(); }
            }
            const auto *rsum = (const float *)kRtrSum;
            uint32_t top_id[Q4_TOP_K];
            float top_val[Q4_TOP_K];
            for (uint32_t k = 0u; k < Q4_TOP_K; ++k) { top_id[k] = 0u; top_val[k] = -1e30f; }
            float min_top = -1e30f;
            uint32_t min_pos = 0u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                const float *gp = rsum + g * 16u;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float v = gp[k];
                    if (v > min_top) {
                        top_val[min_pos] = v;
                        top_id[min_pos] = g * 16u + k;
                        min_top = top_val[0];
                        min_pos = 0u;
                        for (uint32_t j = 1u; j < Q4_TOP_K; ++j) {
                            if (top_val[j] < min_top) { min_top = top_val[j]; min_pos = j; }
                        }
                    }
                }
            }
            float mx = top_val[0];
            for (uint32_t k = 1u; k < Q4_TOP_K; ++k) if (top_val[k] > mx) mx = top_val[k];
            auto *rr = (MoeRowRoute *)(Q4_AUX_L1_ADDR + 0x5000u);
            float wsum = 0.0f;
            for (uint32_t k = 0u; k < Q4_TOP_K; ++k) {
                const float p = gl_rv::fast_expf(top_val[k] - mx);
                rr->exp_id[k] = uint16_t(top_id[k]);
                rr->exp_w[k] = p;
                wsum += p;
            }
            const float inv_w = (wsum > 0.0f) ? gl_rv::fast_rcp(wsum) : 0.0f;
            for (uint32_t k = 0u; k < Q4_TOP_K; ++k) rr->exp_w[k] *= inv_w;
            FENCE();
            if (rank == 0u) {
                copy_u32(kRtrRouteBuf, Q4_AUX_L1_ADDR + 0x5000u, sizeof(MoeRowRoute) >> 2);
            } else {
                noc0_write_sync(c.core0_noc0, kRtrRouteBuf + rank * 64u, Q4_AUX_L1_ADDR + 0x5000u, sizeof(MoeRowRoute));
            }
        }

        // Core 0 only deduplicates M*8 expert IDs + sums shared_gate + mcasts MoeBatchBcast ONCE!
        sync_chip_then_root([&]() {
            auto *bb = (MoeBatchBcast *)kBatchBcast;
            uint8_t exp_mask[Q4_NUM_EXPERTS]{};
            for (uint32_t r = 0u; r < M; ++r) {
                const auto *rr = (const MoeRowRoute *)(kRtrRouteBuf + r * 64u);
                for (uint32_t k = 0u; k < Q4_TOP_K; ++k) {
                    const uint16_t eid = rr->exp_id[k];
                    bb->exp_id[r][k] = eid;
                    bb->exp_w[r][k] = rr->exp_w[k];
                    exp_mask[eid] |= uint8_t(1u << r);
                }
                float sg_tot = 0.0f;
                for (uint32_t b = 0u; b < 8u; ++b) {
                    sg_tot += ((const float *)(Q4_REDUCE_BUF_ADDR + (b * 4u + (r >> 1)) * 16u))[r & 1u];
                }
                bb->shared_gate[r] = fast_sigmoid_bf16(sg_tot);
            }
            uint32_t nm = 0u, ns = 0u;
            for (uint32_t e = 0u; e < Q4_NUM_EXPERTS; ++e) {
                const uint8_t mk = exp_mask[e];
                if (mk == 0u) continue;
                if ((mk & (mk - 1u)) != 0u) {
                    bb->multi_eid[nm] = uint16_t(e);
                    bb->multi_mask[nm] = mk;
                    ++nm;
                } else {
                    uint32_t r0 = 0u;
                    while (((mk >> r0) & 1u) == 0u) ++r0;
                    bb->solo_eid[ns] = uint16_t(e);
                    bb->solo_row[ns] = uint8_t(r0);
                    ++ns;
                }
            }
            bb->n_multi = nm;
            bb->n_solo = ns;
            FENCE();
            noc0_mcast_all(kBatchBcast, kBatchBcast, sizeof(MoeBatchBcast));
        });
        const uint32_t tm1 = wall_clock();
        if (rank == 0u) { g_sub_cyc[13] += (tm1 - t0); cyc_gu += (tm1 - t0); }

        const auto *bb = (const MoeBatchBcast *)kBatchBcast;
        auto *tx_h = (uint16_t *)(Q4_AUX_L1_ADDR + 0x2000u);

        // 2. Shared Expert ONCE for ALL M tokens (num_rows = 8)!
        {
            const uint32_t cur_exp_h = exp_ping ? kExpH1 : kExpH0;
            exp_ping ^= 1u;
            const uint32_t tgu0 = wall_clock();
            if (c.bank_sub < 4u) {
                const uint32_t lp = c.bank_sub;
                const uint32_t gp = lp * 8u + bank;
                run_mvmul_range(c.dram_noc0, L.moe_shared_gu_dram, lp * 2u, lp * 2u + 2u,
                                Q4_DIM >> 4, Q4_DIM * wfmt_mul(L.shared_fmt), L.shared_fmt, 8u, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 2u);
                const auto *g_all = (const float *)(Q4_LOCAL_OUT_ADDR + 0u * 512u);
                const auto *u_all = (const float *)(Q4_LOCAL_OUT_ADDR + 1u * 512u);
                for (uint32_t r = 0u; r < 8u; ++r) {
                    uint16_t *dst = tx_h + r * 16u;
                    if (r < M) {
                        const float *g_out = g_all + r * 16u;
                        const float *u_out = u_all + r * 16u;
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            dst[k + 0u] = fast_f32_to_bf16(g_out[k + 0u] * u_out[k + 0u]);
                            dst[k + 1u] = fast_f32_to_bf16(g_out[k + 1u] * u_out[k + 1u]);
                            dst[k + 2u] = fast_f32_to_bf16(g_out[k + 2u] * u_out[k + 2u]);
                            dst[k + 3u] = fast_f32_to_bf16(g_out[k + 3u] * u_out[k + 3u]);
                        }
                    } else {
                        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                    }
                }
                FENCE();
                noc0_write_sync(c.core0_noc0, cur_exp_h + gp * 256u, Q4_AUX_L1_ADDR + 0x2000u, 256u);
            }
            sync_chip_then_root([&]() {
                noc0_mcast_all(cur_exp_h, cur_exp_h, 32u * 256u);
            });
            const uint32_t tdn0 = wall_clock();
            if (rank == 0u) { cyc_gu += (tdn0 - tgu0); g_sub_cyc[14] += (tdn0 - tgu0); }

            run_mvmul_range(c.dram_noc0, L.moe_shared_dn_dram, ds0, ds1, Q4_MOE_INTER >> 4,
                            Q4_MOE_INTER * wfmt_mul(L.shared_fmt), L.shared_fmt, 8u, cur_exp_h);
            const auto *dout = (const float *)Q4_LOCAL_OUT_ADDR;
            for (uint32_t i = 0u; i < dn_n; ++i) {
                for (uint32_t r = 0u; r < M; ++r) {
                    const float swt = bb->shared_gate[r];
                    float *dst_s = slot_acc + ((r * 9u + 8u) * dn_n + i) * 16u;
                    const float *src = dout + (i * 8u + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst_s[k] = swt * src[k];
                }
            }
            if (rank == 0u) cyc_dn += (wall_clock() - tdn0);
        }

        // 3a. Multi-row routed experts (cnt >= 2) in double-buffered waves of up to 16 (balanced ds=15 dn!)
        for (uint32_t w0 = 0u; w0 < bb->n_multi; w0 += 16u) {
            const uint32_t cur_exp_h = exp_ping ? kExpH1 : kExpH0;
            exp_ping ^= 1u;
            const uint32_t nw = (bb->n_multi - w0 < 16u) ? (bb->n_multi - w0) : 16u;
            const uint32_t tgu0 = wall_clock();
            uint32_t p0 = 0u, p1 = 0u;
            my_bank_range(nw * 4u, p0, p1);
            const uint32_t n_rp = p1 - p0;
            if (n_rp > 0u) {
                uint32_t r_dram[16];
                for (uint32_t j = 0u; j < n_rp; ++j) {
                    const uint32_t p = p0 + j;
                    const uint32_t wi = p >> 2;
                    const uint32_t lp = p & 3u;
                    const uint32_t eid = bb->multi_eid[w0 + wi];
                    const uint32_t base = L.moe_exp_gu_dram + eid * L.moe_exp_gu_stride + (lp * 2u) * (Q4_DIM * 9u);
                    r_dram[j * 2u + 0u] = base;
                    r_dram[j * 2u + 1u] = base + Q4_DIM * 9u;
                }
                run_mvmul_list(c.dram_noc0, r_dram, 0u, n_rp * 2u, Q4_DIM >> 4, Q4_DIM * 9u, Q4_WFMT_BFP4_NT, 8u,
                               Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 2u);
                for (uint32_t j = 0u; j < n_rp; ++j) {
                    const uint32_t p = p0 + j;
                    const uint32_t wi = p >> 2;
                    const uint32_t gp = (p & 3u) * 8u + bank;
                    const uint8_t mk = bb->multi_mask[w0 + wi];
                    const auto *g_all = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 0u) * 512u);
                    const auto *u_all = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 1u) * 512u);
                    uint16_t *dst_blk = tx_h + j * 128u;
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        uint16_t *dst = dst_blk + r * 16u;
                        if ((mk >> r) & 1u) {
                            const float *g_out = g_all + r * 16u;
                            const float *u_out = u_all + r * 16u;
                            for (uint32_t k = 0u; k < 16u; k += 4u) {
                                dst[k + 0u] = fast_f32_to_bf16(g_out[k + 0u] * u_out[k + 0u]);
                                dst[k + 1u] = fast_f32_to_bf16(g_out[k + 1u] * u_out[k + 1u]);
                                dst[k + 2u] = fast_f32_to_bf16(g_out[k + 2u] * u_out[k + 2u]);
                                dst[k + 3u] = fast_f32_to_bf16(g_out[k + 3u] * u_out[k + 3u]);
                            }
                        } else {
                            for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                        }
                    }
                    FENCE();
                    noc0_write_nb(c.core0_noc0, cur_exp_h + wi * 8192u + gp * 256u,
                                  Q4_AUX_L1_ADDR + 0x2000u + j * 256u, 256u);
                }
                noc0_wait_writes();
            }
            sync_chip_mcast_dual(cur_exp_h, cur_exp_h, nw * 8192u);
            const uint32_t tdn0 = wall_clock();
            if (rank == 0u) { cyc_gu += (tdn0 - tgu0); g_sub_cyc[14] += (tdn0 - tgu0); }

            const uint32_t lep_dn = ++g_local_ep;
            const uint32_t loc_n = (bal_dn && c.bank_sub == 14u) ? 1u : dn_n;
            uint32_t dn_dram[32];
            auto *dn_xlist = (uint32_t *)(Q4_AUX_L1_ADDR + 0x5400u);
            uint32_t idx = 0u;
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t eid = bb->multi_eid[w0 + wi];
                const uint32_t ebase = L.moe_exp_dn_dram + eid * L.moe_exp_dn_stride;
                const uint32_t ex = cur_exp_h + wi * 8192u;
                for (uint32_t i = 0u; i < loc_n; ++i) {
                    dn_dram[idx] = ebase + (ds0 + i) * (Q4_MOE_INTER * 9u);
                    dn_xlist[idx] = ex;
                    ++idx;
                }
            }
            uint32_t help_wi[4];
            uint32_t n_help = 0u;
            if (bal_dn) {
                for (uint32_t wi = c.bank_sub; wi < nw; wi += 15u) {
                    const uint32_t eid = bb->multi_eid[w0 + wi];
                    dn_dram[idx] = L.moe_exp_dn_dram + eid * L.moe_exp_dn_stride + 15u * (Q4_MOE_INTER * 9u);
                    dn_xlist[idx] = cur_exp_h + wi * 8192u;
                    help_wi[n_help++] = wi;
                    ++idx;
                }
            }
            FENCE();
            run_mvmul_list(c.dram_noc0, dn_dram, Q4_AUX_L1_ADDR + 0x5400u, idx, Q4_MOE_INTER >> 4,
                           Q4_MOE_INTER * 9u, Q4_WFMT_BFP4_NT, 8u);
            const auto *dout = (const float *)Q4_LOCAL_OUT_ADDR;
            if (bal_dn && n_help > 0u) {
                const uint32_t h_base = nw * loc_n;
                if (c.bank_sub < 14u) {
                    const uint32_t tgt14 = c.all_coords[14u * 8u + bank];
                    auto *tx_p = (float *)(Q4_AUX_L1_ADDR + 0x2000u);
                    uint32_t tx_n = 0u;
                    for (uint32_t hj = 0u; hj < n_help; ++hj) {
                        const uint32_t wi = help_wi[hj];
                        const uint32_t eid = bb->multi_eid[w0 + wi];
                        const uint8_t mk = bb->multi_mask[w0 + wi];
                        for (uint32_t r = 0u; r < M; ++r) {
                            if (((mk >> r) & 1u) == 0u) continue;
                            for (uint32_t es = 0u; es < Q4_TOP_K; ++es) {
                                if (bb->exp_id[r][es] != eid) continue;
                                const float wt = bb->exp_w[r][es];
                                float *dp = tx_p + tx_n * 16u;
                                const float *src = dout + ((h_base + hj) * 8u + r) * 16u;
                                for (uint32_t k = 0u; k < 16u; ++k) dp[k] = wt * src[k];
                                FENCE();
                                noc0_write_nb(tgt14, kSlotAccBuf + ((r * 9u + es) * 2u + 1u) * 64u,
                                              Q4_AUX_L1_ADDR + 0x2000u + tx_n * 64u, 64u);
                                ++tx_n;
                            }
                        }
                    }
                    noc0_wait_writes();
                    auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
                    fl[0] = lep_dn; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
                    FENCE();
                    noc0_write_sync(tgt14, kDnHelpFlag + c.bank_sub * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
                } else {
                    for (uint32_t hj = 0u; hj < n_help; ++hj) {
                        const uint32_t wi = help_wi[hj];
                        const uint32_t eid = bb->multi_eid[w0 + wi];
                        const uint8_t mk = bb->multi_mask[w0 + wi];
                        for (uint32_t r = 0u; r < M; ++r) {
                            if (((mk >> r) & 1u) == 0u) continue;
                            for (uint32_t es = 0u; es < Q4_TOP_K; ++es) {
                                if (bb->exp_id[r][es] != eid) continue;
                                const float wt = bb->exp_w[r][es];
                                float *dst_s = slot_acc + ((r * 9u + es) * 2u + 1u) * 16u;
                                const float *src = dout + ((h_base + hj) * 8u + r) * 16u;
                                for (uint32_t k = 0u; k < 16u; ++k) dst_s[k] = wt * src[k];
                            }
                        }
                    }
                }
            }
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t eid = bb->multi_eid[w0 + wi];
                const uint8_t mk = bb->multi_mask[w0 + wi];
                for (uint32_t r = 0u; r < M; ++r) {
                    if (((mk >> r) & 1u) == 0u) continue;
                    for (uint32_t es = 0u; es < Q4_TOP_K; ++es) {
                        if (bb->exp_id[r][es] != eid) continue;
                        const float wt = bb->exp_w[r][es];
                        for (uint32_t i = 0u; i < loc_n; ++i) {
                            float *dst_s = slot_acc + ((r * 9u + es) * dn_n + i) * 16u;
                            const float *src = dout + ((wi * loc_n + i) * 8u + r) * 16u;
                            for (uint32_t k = 0u; k < 16u; ++k) dst_s[k] = wt * src[k];
                        }
                    }
                }
            }
            if (bal_dn && c.bank_sub == 14u) {
                const uint32_t nh_max = (nw < 14u) ? nw : 14u;
                for (uint32_t h = 0u; h < nh_max; ++h) {
                    volatile uint32_t *arr = (volatile uint32_t *)(kDnHelpFlag + h * 16u);
                    while (*arr < lep_dn) { FENCE(); }
                }
            }
            if (rank == 0u) cyc_dn += (wall_clock() - tdn0);
        }

        // 3b. Solo routed experts (cnt == 1) in ONE SINGLE WAVE of up to 64 (ZERO kRowX copy, balanced ds=15 dn!)
        for (uint32_t w0 = 0u; w0 < bb->n_solo; w0 += 64u) {
            const uint32_t cur_exp_h = exp_ping ? kExpH1 : kExpH0;
            exp_ping ^= 1u;
            const uint32_t nw = (bb->n_solo - w0 < 64u) ? (bb->n_solo - w0) : 64u;
            const uint32_t tgu0 = wall_clock();
            uint32_t p0 = 0u, p1 = 0u;
            my_bank_range(nw * 4u, p0, p1);
            const uint32_t n_rp = p1 - p0;
            if (n_rp > 0u) {
                uint32_t r_dram[36];
                for (uint32_t j = 0u; j < n_rp; ++j) {
                    const uint32_t p = p0 + j;
                    const uint32_t wi = p >> 2;
                    const uint32_t lp = p & 3u;
                    const uint32_t eid = bb->solo_eid[w0 + wi];
                    const uint32_t base = L.moe_exp_gu_dram + eid * L.moe_exp_gu_stride + (lp * 2u) * (Q4_DIM * 9u);
                    r_dram[j * 2u + 0u] = base;
                    r_dram[j * 2u + 1u] = base + Q4_DIM * 9u;
                }
                run_mvmul_list(c.dram_noc0, r_dram, 0u, n_rp * 2u, Q4_DIM >> 4,
                               Q4_DIM * 9u, Q4_WFMT_BFP4_NT, 8u, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 2u);
                for (uint32_t j = 0u; j < n_rp; ++j) {
                    const uint32_t p = p0 + j;
                    const uint32_t wi = p >> 2;
                    const uint32_t gp = (p & 3u) * 8u + bank;
                    const uint32_t r0 = bb->solo_row[w0 + wi];
                    const auto *g_out = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 0u) * 512u + r0 * 64u);
                    const auto *u_out = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 1u) * 512u + r0 * 64u);
                    uint16_t *dst = tx_h + j * 16u;
                    for (uint32_t k = 0u; k < 16u; k += 4u) {
                        dst[k + 0u] = fast_f32_to_bf16(g_out[k + 0u] * u_out[k + 0u]);
                        dst[k + 1u] = fast_f32_to_bf16(g_out[k + 1u] * u_out[k + 1u]);
                        dst[k + 2u] = fast_f32_to_bf16(g_out[k + 2u] * u_out[k + 2u]);
                        dst[k + 3u] = fast_f32_to_bf16(g_out[k + 3u] * u_out[k + 3u]);
                    }
                    FENCE();
                    noc0_write_nb(c.core0_noc0, cur_exp_h + wi * 1024u + gp * 32u,
                                  Q4_AUX_L1_ADDR + 0x2000u + j * 32u, 32u);
                }
                noc0_wait_writes();
            }
            sync_chip_mcast_dual(cur_exp_h, cur_exp_h, nw * 1024u);
            const uint32_t tdn0 = wall_clock();
            if (rank == 0u) { cyc_gu += (tdn0 - tgu0); g_sub_cyc[14] += (tdn0 - tgu0); }

            const uint32_t lep_dn = ++g_local_ep;
            const uint32_t loc_n = (bal_dn && c.bank_sub == 14u) ? 1u : dn_n;
            uint32_t dn_dram[128];
            auto *dn_xlist = (uint32_t *)(Q4_AUX_L1_ADDR + 0x5400u);
            uint32_t idx = 0u;
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t eid = bb->solo_eid[w0 + wi];
                const uint32_t ebase = L.moe_exp_dn_dram + eid * L.moe_exp_dn_stride;
                const uint32_t ex = cur_exp_h + wi * 1024u;
                for (uint32_t i = 0u; i < loc_n; ++i) {
                    dn_dram[idx] = ebase + (ds0 + i) * (Q4_MOE_INTER * 9u);
                    dn_xlist[idx] = ex;
                    ++idx;
                }
            }
            uint32_t help_wi[8];
            uint32_t n_help = 0u;
            if (bal_dn) {
                for (uint32_t wi = c.bank_sub; wi < nw; wi += 15u) {
                    const uint32_t eid = bb->solo_eid[w0 + wi];
                    dn_dram[idx] = L.moe_exp_dn_dram + eid * L.moe_exp_dn_stride + 15u * (Q4_MOE_INTER * 9u);
                    dn_xlist[idx] = cur_exp_h + wi * 1024u;
                    help_wi[n_help++] = wi;
                    ++idx;
                }
            }
            FENCE();
            run_mvmul_list(c.dram_noc0, dn_dram, Q4_AUX_L1_ADDR + 0x5400u, idx, Q4_MOE_INTER >> 4,
                           Q4_MOE_INTER * 9u, Q4_WFMT_BFP4_NT, 1u);
            const auto *dout = (const float *)Q4_LOCAL_OUT_ADDR;
            if (bal_dn && n_help > 0u) {
                const uint32_t h_base = nw * loc_n;
                if (c.bank_sub < 14u) {
                    const uint32_t tgt14 = c.all_coords[14u * 8u + bank];
                    auto *tx_p = (float *)(Q4_AUX_L1_ADDR + 0x2000u);
                    uint32_t tx_n = 0u;
                    for (uint32_t hj = 0u; hj < n_help; ++hj) {
                        const uint32_t wi = help_wi[hj];
                        const uint32_t eid = bb->solo_eid[w0 + wi];
                        const uint32_t r0 = bb->solo_row[w0 + wi];
                        for (uint32_t es = 0u; es < Q4_TOP_K; ++es) {
                            if (bb->exp_id[r0][es] != eid) continue;
                            const float wt = bb->exp_w[r0][es];
                            float *dp = tx_p + tx_n * 16u;
                            const float *src = dout + (h_base + hj) * 16u;
                            for (uint32_t k = 0u; k < 16u; ++k) dp[k] = wt * src[k];
                            FENCE();
                            noc0_write_nb(tgt14, kSlotAccBuf + ((r0 * 9u + es) * 2u + 1u) * 64u,
                                          Q4_AUX_L1_ADDR + 0x2000u + tx_n * 64u, 64u);
                            ++tx_n;
                        }
                    }
                    noc0_wait_writes();
                    auto *fl = (volatile uint32_t *)(Q4_AUX_L1_ADDR + 0x5200u);
                    fl[0] = lep_dn; fl[1] = 0u; fl[2] = 0u; fl[3] = 0u;
                    FENCE();
                    noc0_write_sync(tgt14, kDnHelpFlag + c.bank_sub * 16u, Q4_AUX_L1_ADDR + 0x5200u, 16u);
                } else {
                    for (uint32_t hj = 0u; hj < n_help; ++hj) {
                        const uint32_t wi = help_wi[hj];
                        const uint32_t eid = bb->solo_eid[w0 + wi];
                        const uint32_t r0 = bb->solo_row[w0 + wi];
                        for (uint32_t es = 0u; es < Q4_TOP_K; ++es) {
                            if (bb->exp_id[r0][es] != eid) continue;
                            const float wt = bb->exp_w[r0][es];
                            float *dst_s = slot_acc + ((r0 * 9u + es) * 2u + 1u) * 16u;
                            const float *src = dout + (h_base + hj) * 16u;
                            for (uint32_t k = 0u; k < 16u; ++k) dst_s[k] = wt * src[k];
                        }
                    }
                }
            }
            for (uint32_t wi = 0u; wi < nw; ++wi) {
                const uint32_t eid = bb->solo_eid[w0 + wi];
                const uint32_t r0 = bb->solo_row[w0 + wi];
                for (uint32_t es = 0u; es < Q4_TOP_K; ++es) {
                    if (bb->exp_id[r0][es] != eid) continue;
                    const float wt = bb->exp_w[r0][es];
                    for (uint32_t i = 0u; i < loc_n; ++i) {
                        float *dst_s = slot_acc + ((r0 * 9u + es) * dn_n + i) * 16u;
                        const float *src = dout + (wi * loc_n + i) * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) dst_s[k] = wt * src[k];
                    }
                }
            }
            if (bal_dn && c.bank_sub == 14u) {
                const uint32_t nh_max = (nw < 14u) ? nw : 14u;
                for (uint32_t h = 0u; h < nh_max; ++h) {
                    volatile uint32_t *arr = (volatile uint32_t *)(kDnHelpFlag + h * 16u);
                    while (*arr < lep_dn) { FENCE(); }
                }
            }
            if (rank == 0u) cyc_dn += (wall_clock() - tdn0);
        }

        // Deterministic register accumulation directly into Q4_LOCAL_OUT_ADDR (exact e_slot 0..7 + shared(8) order!)
        const uint32_t tmi = wall_clock();
        auto *out_f = (float *)Q4_LOCAL_OUT_ADDR;
        for (uint32_t i = 0u; i < dn_n; ++i) {
            for (uint32_t r = 0u; r < M; ++r) {
                float *dst = out_f + (i * 8u + r) * 16u;
                const float *s0 = slot_acc + ((r * 9u + 0u) * dn_n + i) * 16u;
                const float *s1 = slot_acc + ((r * 9u + 1u) * dn_n + i) * 16u;
                const float *s2 = slot_acc + ((r * 9u + 2u) * dn_n + i) * 16u;
                const float *s3 = slot_acc + ((r * 9u + 3u) * dn_n + i) * 16u;
                const float *s4 = slot_acc + ((r * 9u + 4u) * dn_n + i) * 16u;
                const float *s5 = slot_acc + ((r * 9u + 5u) * dn_n + i) * 16u;
                const float *s6 = slot_acc + ((r * 9u + 6u) * dn_n + i) * 16u;
                const float *s7 = slot_acc + ((r * 9u + 7u) * dn_n + i) * 16u;
                const float *s8 = slot_acc + ((r * 9u + 8u) * dn_n + i) * 16u;
                for (uint32_t k = 0u; k < 16u; k += 4u) {
                    dst[k + 0u] = (((((((s0[k + 0u] + s1[k + 0u]) + s2[k + 0u]) + s3[k + 0u]) + s4[k + 0u]) + s5[k + 0u]) + s6[k + 0u]) + s7[k + 0u]) + s8[k + 0u];
                    dst[k + 1u] = (((((((s0[k + 1u] + s1[k + 1u]) + s2[k + 1u]) + s3[k + 1u]) + s4[k + 1u]) + s5[k + 1u]) + s6[k + 1u]) + s7[k + 1u]) + s8[k + 1u];
                    dst[k + 2u] = (((((((s0[k + 2u] + s1[k + 2u]) + s2[k + 2u]) + s3[k + 2u]) + s4[k + 2u]) + s5[k + 2u]) + s6[k + 2u]) + s7[k + 2u]) + s8[k + 2u];
                    dst[k + 3u] = (((((((s0[k + 3u] + s1[k + 3u]) + s2[k + 3u]) + s3[k + 3u]) + s4[k + 3u]) + s5[k + 3u]) + s6[k + 3u]) + s7[k + 3u]) + s8[k + 3u];
                }
            }
        }
        gather_and_inject_hc(M, num_rows);
        if (rank == 0u) g_sub_cyc[15] += (wall_clock() - tmi);
        return;
    }

    // M == 1: copy mo_acc -> Q4_LOCAL_OUT_ADDR and gather + inject into X_HC!
    const uint32_t tmi = wall_clock();
    copy_u32(Q4_LOCAL_OUT_ADDR, Q4_AUX_L1_ADDR, dn_n * num_rows * 16u);
    gather_and_inject_hc(M, num_rows);
    if (rank == 0u) g_sub_cyc[15] += (wall_clock() - tmi);
}

// ---- Reset Slot State (zero GDN S, GDN conv, PLE conv on all 8 banks!) ----
[[gnu::noinline, gnu::optimize("Os")]] static void run_reset_slot(uint32_t slot) {
    const volatile Q4DecCfg &c = cfg_ro();
    // 1 core per bank (bank_sub == 0) zeroes its bank's GDN state, GDN conv, and PLE conv!
    if (c.bank_sub == 0u) {
        auto *z = (uint32_t *)Q4_W_RING_ADDR;
        for (uint32_t i = 0u; i < 4096u; ++i) z[i] = 0u; // 16 KiB zero buffer
        FENCE();
        auto zero_region = [&](uint32_t base, uint32_t total_bytes) {
            uint32_t off = 0u;
            while (off < total_bytes) {
                const uint32_t ch = (total_bytes - off > 16384u) ? 16384u : (total_bytes - off);
                noc1_write_sync(c.dram_noc1, base + off, Q4_W_RING_ADDR, ch, c.dram_bank & 3u);
                off += ch;
            }
        };
        zero_region(c.gdn_state_base + slot * c.gdn_slot_stride, c.gdn_slot_stride);
        zero_region(c.gdn_conv_base + slot * c.gdn_conv_slot_stride, c.gdn_conv_slot_stride);
        zero_region(c.ple_conv_base + slot * Q4_PLE_CONV_BANK, Q4_PLE_CONV_BANK);
    }
    sync_chip();
}

// ---- Full Decode Step (M = 1..8) ----
[[gnu::noinline]] static void run_decode_step() {
    const volatile Q4DecCfg &c = cfg_ro();
    volatile Q4DecCmd &cmd = cmd_rw();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    const uint32_t M = cmd.num_rows;
    const uint32_t num_rows = (M <= 1u) ? 1u : 8u;
    const uint32_t t_start = wall_clock();
    uint32_t cyc_hc = 0u, cyc_ple = 0u, cyc_gdn = 0u, cyc_fa = 0u, cyc_gu = 0u, cyc_dn = 0u, cyc_lmh = 0u;
    if (rank == 0u) { for (uint32_t i = 0u; i < 16u; ++i) g_sub_cyc[i] = 0u; }

    // 1. Load initial embeddings [M][2048] FP32 -> repeat across 4 HC streams into each core's [hc_s0, hc_s1) shard!
    if (rank == 0u) {
        noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_X_IN, Q4_W_RING_ADDR, M * Q4_DIM * 4u);
        noc0_mcast_all(Q4_W_RING_ADDR, Q4_W_RING_ADDR, M * Q4_DIM * 4u);
    }
    sync_chip();

    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    const uint32_t hc_n = ds_n * 4u;
    {
        auto *x_hc = (float *)Q4_X_HC_SHARD_ADDR;
        const auto *emb = (const float *)Q4_W_RING_ADDR;
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t global_ds = (ds0 + i) * 8u + bank;
            for (uint32_t st = 0u; st < 4u; ++st) {
                const uint32_t idx = i * 4u + st;
                for (uint32_t r = 0u; r < num_rows; ++r) {
                    float *dst = x_hc + (idx * num_rows + r) * 16u;
                    if (r < M) {
                        const float *src = emb + r * Q4_DIM + global_ds * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k];
                    } else {
                        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0.0f;
                    }
                }
            }
        }
    }

    // 2. Run all layers 0 .. num_layers-1
    float dbg_norms[Q4_NUM_LAYERS]{};
    auto xhc_norm_dbg = [&]() -> float {
        float lss = 0.0f;
        const auto *xh = (const float *)Q4_X_HC_SHARD_ADDR;
        for (uint32_t i = 0u; i < hc_n; ++i) {
            const float *xp = xh + (i * num_rows + 0u) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) lss += xp[k] * xp[k];
        }
        auto *tx = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
        tx[0] = lss; tx[1] = 0.0f; tx[2] = 0.0f; tx[3] = 0.0f;
        FENCE();
        noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + rank * 16u, Q4_AUX_L1_ADDR + 0x5000u, 16u);
        sync_chip();
        float res = 0.0f;
        if (rank == 0u) {
            float tot = 0.0f;
            for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                tot += ((const float *)(Q4_REDUCE_BUF_ADDR + cr * 16u))[0];
            }
            res = fast_sqrt_pos(tot);
        }
        sync_chip();
        return res;
    };
    for (uint32_t l = 0u; l < c.num_layers; ++l) {
        const volatile Q4LayerDesc &L = layer_ro(l);

        if (l == 1u && L.ple_key_dram != 0u) {
            if (rank == 0u) cmd.stage_cycles[7] = (l << 8) | 1u;
            const uint32_t t0 = wall_clock();
            run_ple(L, M, num_rows);
            if (rank == 0u) cyc_ple += (wall_clock() - t0);
        }

        {
            if (rank == 0u) cmd.stage_cycles[7] = (l << 8) | 2u;
            const uint32_t t0 = wall_clock();
            run_hc(L.ahc_norm_dram, L.ahc_w_down_dram, L.ahc_w_up_dram, L.ahc_w_inj_dram, true, M, num_rows, L.hc_fmt);
            if (rank == 0u) cyc_hc += (wall_clock() - t0);
        }

        if (L.is_full_attn) {
            if (rank == 0u) cmd.stage_cycles[7] = (l << 8) | 3u;
            const uint32_t t0 = wall_clock();
            run_fa(L, M, num_rows);
            if (rank == 0u) cyc_fa += (wall_clock() - t0);
        } else {
            if (rank == 0u) cmd.stage_cycles[7] = (l << 8) | 4u;
            const uint32_t t0 = wall_clock();
            run_gdn(L, M, num_rows);
            if (rank == 0u) cyc_gdn += (wall_clock() - t0);
        }

        {
            if (rank == 0u) cmd.stage_cycles[7] = (l << 8) | 5u;
            const uint32_t t0 = wall_clock();
            run_hc(L.mhc_norm_dram, L.mhc_w_down_dram, L.mhc_w_up_dram, L.mhc_w_inj_dram, true, M, num_rows, L.hc_fmt);
            if (rank == 0u) cyc_hc += (wall_clock() - t0);
        }

        if (rank == 0u) cmd.stage_cycles[7] = (l << 8) | 6u;
        run_moe(L, M, num_rows, cyc_gu, cyc_dn);

        // Optional DFlash-2 target tap capture (flags & 8u) after target layers {19, 23, 27, 31, 35}!
        // Collapses 4 HC streams via mean(x_hc, dim=stream) -> Q4_DSCR_TAPS[ti][r][2048] FP32!
        if ((cmd.flags & 8u) != 0u && (l == 19u || l == 23u || l == 27u || l == 31u || l == 35u)) {
            const uint32_t ti = (l - 19u) >> 2;
            const uint32_t tap_base = c.scratch_dram_addr + Q4_DSCR_TAPS + ti * Q4_DSCR_TAP_STRIDE;
            const auto *xh = (const float *)Q4_X_HC_SHARD_ADDR;
            auto *tx_t = (float *)(Q4_AUX_L1_ADDR + 0x5000u); // ds_n * M * 64 B <= 1,024 B
            uint32_t wr_t = PHYS_RD32(kNoc1WrAck);
            for (uint32_t i = 0u; i < ds_n; ++i) {
                const uint32_t global_ds = (ds0 + i) * 8u + bank;
                for (uint32_t r = 0u; r < M; ++r) {
                    const float *s0p = xh + ((i * 4u + 0u) * num_rows + r) * 16u;
                    const float *s1p = xh + ((i * 4u + 1u) * num_rows + r) * 16u;
                    const float *s2p = xh + ((i * 4u + 2u) * num_rows + r) * 16u;
                    const float *s3p = xh + ((i * 4u + 3u) * num_rows + r) * 16u;
                    float *dst = tx_t + (i * M + r) * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        dst[k] = 0.25f * ((s0p[k] + s1p[k]) + (s2p[k] + s3p[k]));
                    }
                    FENCE();
                    noc1_write_nb(ch0_w, tap_base + (r * Q4_DIM + global_ds * 16u) * 4u,
                                  Q4_AUX_L1_ADDR + 0x5000u + (i * M + r) * 64u, 64u, wr_t, bank & 3u);
                }
            }
            noc1_wait_writes(wr_t);
        }

        if (cmd.flags & 4u) {
            const float nrm = xhc_norm_dbg();
            if (rank == 0u) dbg_norms[l] = nrm;
        }
    }
    if ((cmd.flags & 4u) && rank == 0u) {
        auto *dst_n = (float *)(Q4_AUX_L1_ADDR + 0x5100u);
        for (uint32_t l = 0u; l < Q4_NUM_LAYERS; ++l) dst_n[l] = dbg_norms[l];
        FENCE();
        noc1_write_sync(ch0_w, c.scratch_dram_addr + Q4_DSCR_LAYER_NORM, Q4_AUX_L1_ADDR + 0x5100u,
                        Q4_NUM_LAYERS * 4u, 0u);
    }

    // 3. Final Hyper-Connection mixer (use_combine=false) -> mixed[M][2048] BF16 in Q4_X_ACT_ADDR!
    {
        const uint32_t t0 = wall_clock();
        run_hc(c.fhc_norm_dram, c.fhc_w_down_dram, c.fhc_w_up_dram, 0u, false, M, num_rows);
        if (rank == 0u) cyc_hc += (wall_clock() - t0);
    }

    // 4. LM Head ([248320, 2048], 1940 spb) in chunks of <= 128 strips (fits in Q4_LOCAL_OUT_ADDR 112 KiB!)
    if ((cmd.flags & 2u) == 0u) {
        const uint32_t t0 = wall_clock();
        uint32_t ls0 = 0u, ls1 = 0u;
        my_bank_range(Q4_VOCAB_SPB, ls0, ls1);
        const uint32_t max_chunk = (num_rows == 1u) ? 128u : 64u;
        const bool write_logits = (cmd.flags & 1u) != 0u;
        const uint32_t logits_dram = c.scratch_dram_addr + Q4_DSCR_LOGITS;

        float best_val[Q4_MAX_M];
        uint32_t best_id[Q4_MAX_M];
        for (uint32_t r = 0u; r < M; ++r) { best_val[r] = -1e30f; best_id[r] = 0u; }

        if (!write_logits && c.lmhead_bfp4_dram != 0u && (ls1 - ls0) <= 132u) {
            // RapidTT-style 100%-lossless 2-stage LM head:
            // Stage 1: Full-vocab BFP4 screening (2x less DRAM bandwidth), recording per-strip max in L1.
            auto *strip_max = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
            for (uint32_t s = ls0; s < ls1; s += max_chunk) {
                const uint32_t se = (s + max_chunk < ls1) ? (s + max_chunk) : ls1;
                run_mvmul_range(c.dram_noc0, c.lmhead_bfp4_dram, s, se, Q4_DIM >> 4, Q4_DIM * 9u, Q4_WFMT_BFP4, num_rows);
                const auto *lo = (const float *)Q4_LOCAL_OUT_ADDR;
                for (uint32_t i = 0u; i < (se - s); ++i) {
                    const uint32_t loc = (s + i) - ls0;
                    for (uint32_t r = 0u; r < M; ++r) {
                        const float *lp = lo + (i * num_rows + r) * 16u;
                        float sm = -1e30f;
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            if (lp[k] > sm) sm = lp[k];
                        }
                        strip_max[loc * M + r] = sm;
                        if (sm > best_val[r]) best_val[r] = sm;
                    }
                }
            }
            // Reduce Stage-1 global max per row across 120 cores at Core 0, then mcast threshold (gmax - 5.5f)
            auto *am_tx = (uint32_t *)(Q4_AUX_L1_ADDR + 0x5000u);
            for (uint32_t r = 0u; r < M; ++r) am_tx[r] = gl_rv::f32_bits(best_val[r]);
            FENCE();
            noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + rank * 32u, Q4_AUX_L1_ADDR + 0x5000u, 32u);
            sync_chip();
            if (rank == 0u) {
                auto *gth = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
                for (uint32_t r = 0u; r < M; ++r) {
                    float gm = -1e30f;
                    for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                        const auto *p = (const uint32_t *)(Q4_REDUCE_BUF_ADDR + cr * 32u);
                        const float v = gl_rv::bits_f32(p[r]);
                        if (v > gm) gm = v;
                    }
                    gth[r] = gm - 5.5f;
                }
                FENCE();
                noc0_mcast_all(Q4_AUX_L1_ADDR + 0x5000u, Q4_AUX_L1_ADDR + 0x5000u, 32u);
            }
            sync_chip();

            // Stage 2: Exact BFP8 recompute ONLY on candidate strips within 5.5 of Stage-1 global max!
            const auto *gth = (const float *)(Q4_AUX_L1_ADDR + 0x5000u);
            for (uint32_t r = 0u; r < M; ++r) { best_val[r] = -1e30f; best_id[r] = 0u; }
            for (uint32_t loc = 0u; loc < (ls1 - ls0); ++loc) {
                bool cand = false;
                for (uint32_t r = 0u; r < M; ++r) {
                    if (strip_max[loc * M + r] >= gth[r]) { cand = true; break; }
                }
                if (!cand) continue;
                const uint32_t s = ls0 + loc;
                run_mvmul_range(c.dram_noc0, c.lmhead_dram, s, s + 1u, Q4_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, num_rows);
                const auto *lo = (const float *)Q4_LOCAL_OUT_ADDR;
                const uint32_t v0 = (s * 8u + bank) * 16u;
                for (uint32_t r = 0u; r < M; ++r) {
                    const float *lp = lo + r * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        if (lp[k] > best_val[r]) { best_val[r] = lp[k]; best_id[r] = v0 + k; }
                    }
                }
            }
        } else {
            for (uint32_t s = ls0; s < ls1; s += max_chunk) {
                const uint32_t se = (s + max_chunk < ls1) ? (s + max_chunk) : ls1;
                run_mvmul_range(c.dram_noc0, c.lmhead_dram, s, se, Q4_DIM >> 4, c.lmhead_sb, c.lmhead_fmt, num_rows);
                const auto *lo = (const float *)Q4_LOCAL_OUT_ADDR;
                uint32_t wr = PHYS_RD32(kNoc1WrAck);
                for (uint32_t i = 0u; i < (se - s); ++i) {
                    const uint32_t g = (s + i) * 8u + bank;
                    const uint32_t v0 = g * 16u;
                    for (uint32_t r = 0u; r < M; ++r) {
                        const float *lp = lo + (i * num_rows + r) * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            if (lp[k] > best_val[r]) { best_val[r] = lp[k]; best_id[r] = v0 + k; }
                        }
                        if (write_logits) {
                            noc1_write_nb(ch0_w, logits_dram + (r * Q4_VOCAB_SIZE + v0) * 4u,
                                          Q4_LOCAL_OUT_ADDR + (i * num_rows + r) * 64u, 64u, wr, bank & 3u);
                        }
                    }
                }
                if (write_logits) noc1_wait_writes(wr);
            }
        }

        // Reduce local argmax across all 120 cores at Core 0!
        auto *am_tx = (uint32_t *)(Q4_AUX_L1_ADDR + 0x5000u);
        for (uint32_t r = 0u; r < M; ++r) {
            am_tx[r * 2u + 0u] = best_id[r];
            am_tx[r * 2u + 1u] = gl_rv::f32_bits(best_val[r]);
        }
        FENCE();
        noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + rank * 64u, Q4_AUX_L1_ADDR + 0x5000u, 64u);
        sync_chip();

        if (rank == 0u) {
            for (uint32_t r = 0u; r < M; ++r) {
                uint32_t bid = 0u;
                float bval = -1e30f;
                for (uint32_t cr = 0u; cr < c.num_cores; ++cr) {
                    const auto *p = (const uint32_t *)(Q4_REDUCE_BUF_ADDR + cr * 64u);
                    const float v = gl_rv::bits_f32(p[r * 2u + 1u]);
                    if (v > bval) { bval = v; bid = p[r * 2u + 0u]; }
                }
                cmd.argmax_id[r] = bid;
                cmd.argmax_val[r] = bval;
            }
            cyc_lmh = wall_clock() - t0;
        }
    }

    if (rank == 0u) {
        const uint32_t tot = wall_clock() - t_start;
        cmd.dev_cycles = tot;
        cmd.stage_cycles[0] = cyc_hc;
        cmd.stage_cycles[1] = cyc_ple;
        cmd.stage_cycles[2] = cyc_gdn;
        cmd.stage_cycles[3] = cyc_fa;
        cmd.stage_cycles[4] = cyc_gu;
        cmd.stage_cycles[5] = cyc_dn;
        cmd.stage_cycles[6] = cyc_lmh;
        cmd.stage_cycles[7] = tot - (cyc_hc + cyc_ple + cyc_gdn + cyc_fa + cyc_gu + cyc_dn + cyc_lmh);
        for (uint32_t i = 0u; i < 16u; ++i) cmd.sub_cycles[i] = g_sub_cyc[i];
    }
    sync_chip();
}

// ---- Commit Causal Verify Rollback Snapshot acc_idx (0..7) -> Active Slot (~0.10 ms across 120 cores!) ----
[[gnu::noinline, gnu::optimize("Os")]] static void run_commit_verify(uint32_t slot, uint32_t acc_idx) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t t0 = wall_clock();

    // 1. Copy 30 GDN recurrent states in parallel across 96 GDN cores (~0.10 ms!)
    if (c.bank_sub < 12u) {
        const uint32_t lh = c.bank_sub / 3u;
        const uint32_t vs = c.bank_sub % 3u;
        const uint32_t v0 = (vs == 0u) ? 0u : ((vs == 1u) ? 48u : 96u);
        const uint32_t vn = (vs == 2u) ? 32u : 48u;
        const uint32_t tot_sb = vn * 512u;
        const uint32_t src_slot = c.gdn_rb_state_base + acc_idx * c.gdn_slot_stride;
        const uint32_t dst_slot = c.gdn_state_base + slot * c.gdn_slot_stride;
        uint32_t rd_i = PHYS_RD32(kNoc0RdResp);
        uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
        uint32_t wr_t[2]{};
        bool wr_p[2]{false, false};
        for (uint32_t gl = 0u; gl < c.num_gdn_layers; ++gl) {
            const uint32_t pp = gl & 1u;
            const uint32_t buf = Q4_W_RING_ADDR + pp * 0x6000u;
            const uint32_t off = gl * Q4_GDN_LAYER_STATE_BANK + lh * Q4_GDN_HEAD_STATE_BYTES + v0 * 512u;
            if (wr_p[pp]) {
                while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_t[pp]) < 0) {}
                wr_p[pp] = false;
            }
            noc0_read_chunked(c.dram_noc0, src_slot + off, buf, tot_sb, 5u + pp, bank & 3u, rd_i);
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while (!noc_id_idle(kNoc0, 5u + pp)) {}
            FENCE();
            for (uint32_t co = 0u; co < tot_sb; co += 16384u) {
                const uint32_t ch = (tot_sb - co > 16384u) ? 16384u : (tot_sb - co);
                noc1_write_nb(c.dram_noc1, dst_slot + off + co, buf + co, ch, wr_i, bank & 3u);
            }
            wr_t[pp] = wr_i;
            wr_p[pp] = true;
        }
        noc1_wait_writes(wr_i);
    }

    // 2. Copy 30 GDN conv states on cores owning qkv strips
    {
        uint32_t s0 = 0u, s1 = 0u;
        my_bank_range(Q4_GDN_QKVZ_SPB, s0, s1);
        const uint32_t qkv_s1 = (s1 < 64u) ? s1 : 64u;
        const uint32_t n_qkv = (s0 < qkv_s1) ? (qkv_s1 - s0) : 0u;
        if (n_qkv > 0u) {
            const uint32_t hb = n_qkv * 192u;
            const uint32_t src_slot = c.gdn_rb_conv_base + acc_idx * c.gdn_conv_slot_stride;
            const uint32_t dst_slot = c.gdn_conv_base + slot * c.gdn_conv_slot_stride;
            for (uint32_t gl = 0u; gl < c.num_gdn_layers; ++gl) {
                const uint32_t off = gl * Q4_GDN_LAYER_CONV_BANK + s0 * 192u;
                noc0_read_fast(c.dram_noc0, src_slot + off, Q4_AUX_L1_ADDR, hb);
                noc1_write_sync(c.dram_noc1, dst_slot + off, Q4_AUX_L1_ADDR, hb, bank & 3u);
            }
        }
    }

    // 3. Copy PLE conv state across all 120 cores
    {
        uint32_t ds0 = 0u, ds1 = 0u;
        my_bank_range(Q4_DIM_SPB, ds0, ds1);
        const uint32_t hc_s0 = ds0 * 4u;
        const uint32_t hc_n = (ds1 - ds0) * 4u;
        const uint32_t pb = hc_n * 576u;
        noc0_read_fast(c.dram_noc0, c.ple_rb_conv_base + acc_idx * Q4_PLE_CONV_BANK + hc_s0 * 576u, Q4_AUX_L1_ADDR, pb);
        noc1_write_sync(c.dram_noc1, c.ple_conv_base + slot * Q4_PLE_CONV_BANK + hc_s0 * 576u, Q4_AUX_L1_ADDR, pb, bank & 3u);
    }

    sync_chip();
    if (c.core_rank == 0u) cmd_rw().dev_cycles = wall_clock() - t0;
}

// ---- RadixArk Qwen4-35B-A3B DFlash-2 Bare-Metal 5-Layer Drafter (D=2048, I=6144, 16Q/2KV, hd=128, W=2048) ----

[[gnu::noinline, gnu::optimize("Os")]] static void dflash_rmsnorm(const float *in_shard, uint32_t norm_dram, uint32_t m_rows, uint32_t R,
                           float *out_norm_shard) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t rank = c.core_rank;
    const uint32_t bank = c.dram_bank;
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    const uint32_t red_bytes = (m_rows * 4u + 15u) & ~15u;

    float lss[Q4_MAX_M]{};
    for (uint32_t i = 0u; i < ds_n; ++i) {
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float *xp = in_shard + (i * R + r) * 16u;
            float s = 0.0f;
            for (uint32_t k = 0u; k < 16u; ++k) s += xp[k] * xp[k];
            lss[r] += s;
        }
    }
    auto *tx = (float *)(Q4_AUX_L1_ADDR + 0x5000u);
    for (uint32_t r = 0u; r < m_rows; ++r) tx[r] = lss[r];
    FENCE();
    if (c.bank_sub > 0u) {
        noc0_write_sync(c.all_coords[bank], Q4_REDUCE_BUF_ADDR + c.bank_sub * 64u, Q4_AUX_L1_ADDR + 0x5000u, red_bytes);
    }
    sync_chip_bank_reduce([&]() {
        auto *bsum = (float *)(Q4_REDUCE_BUF_ADDR + 2048u + bank * 64u);
        const uint32_t bw = c.bank_workers;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            float tot = lss[r];
            for (uint32_t sub = 1u; sub < bw; ++sub) {
                tot += ((const float *)(Q4_REDUCE_BUF_ADDR + sub * 64u))[r];
            }
            bsum[r] = tot;
        }
        FENCE();
        if (rank > 0u) {
            noc0_write_sync(c.core0_noc0, Q4_REDUCE_BUF_ADDR + 2048u + bank * 64u,
                            Q4_REDUCE_BUF_ADDR + 2048u + bank * 64u, red_bytes);
        }
    }, [&]() {
        auto *ir = (float *)kBcastInvRms;
        const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            float tot = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) tot += ((const float *)(Q4_REDUCE_BUF_ADDR + 2048u + b * 64u))[r];
            ir[r] = gl_rv::fast_rsqrt(tot * kInvDim + kRmsEps);
        }
        FENCE();
        noc0_mcast_all(kBcastInvRms, kBcastInvRms, red_bytes);
    });

    const auto *ir = (const float *)kBcastInvRms;
    auto *nw_all = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
    auto *tile_buf = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
    const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;
    // ONE local-bank read for ds_n norm strips (zero ch0 contention!)
    noc0_read_fast(c.dram_noc0, norm_dram + ds0 * 64u, Q4_AUX_L1_ADDR + 0x0000u, ds_n * 64u);
    for (uint32_t i = 0u; i < ds_n; ++i) {
        const uint32_t g = (ds0 + i) * 8u + bank;
        const float *nw = nw_all + i * 16u;
        uint16_t *tb = tile_buf + i * (x_tile_bytes >> 1);
        for (uint32_t r = 0u; r < R; ++r) {
            uint16_t *dst = tb + r * 16u;
            if (r < m_rows) {
                const float *xp = in_shard + (i * R + r) * 16u;
                float *on = out_norm_shard ? (out_norm_shard + (i * R + r) * 16u) : nullptr;
                const float iv = ir[r];
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float v = xp[k] * iv * nw[k];
                    if (on) on[k] = v;
                    dst[k] = fast_f32_to_bf16(v);
                }
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
            }
        }
        FENCE();
        noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + g * x_tile_bytes,
                      Q4_AUX_L1_ADDR + 0x1000u + i * x_tile_bytes, x_tile_bytes);
    }
    noc0_wait_writes();
    sync_chip_then_root([&]() {
        noc0_mcast_all(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DIM_STRIPS * x_tile_bytes);
    });
}

[[gnu::noinline, gnu::optimize("Os")]] static void dflash_conv_prepare(uint32_t proj_dram, uint32_t base_dram, uint32_t m_rows, uint32_t R) {
    const volatile Q4DecCfg &c = cfg_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t out_stride = R * 64u;
    constexpr uint32_t kDfDynBuf = Q4_X_ACT_ADDR + 0x20000u; // 32 * 512 B = 16 KiB

    uint32_t p0 = 0u, p1 = 0u;
    my_bank_range(Q4_DF_CONV_SPB, p0, p1);
    run_mvmul_range(c.dram_noc0, proj_dram, p0, p1, Q4_DIM >> 4, Q4_DIM * 17u, Q4_WFMT_BFP8, R);
    for (uint32_t i = 0u; i < (p1 - p0); ++i) {
        const uint32_t g = (p0 + i) * 8u + bank;
        noc0_write_nb(c.core0_noc0, kDfDynBuf + g * out_stride, Q4_LOCAL_OUT_ADDR + i * out_stride, out_stride);
    }
    noc0_wait_writes();
    sync_chip_then_root([&]() {
        noc0_mcast_all(kDfDynBuf, kDfDynBuf, 32u * out_stride);
    });

    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;
    const auto *h_norm = (const float *)(Q4_X_HC_SHARD_ADDR + 0x1000u);
    auto *dyn_fin = (float *)(Q4_X_HC_SHARD_ADDR + 0x2000u);
    auto *base_tmp = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
    auto *tile_buf = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
    const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;

    auto read_dyn = [&](uint32_t phase, uint32_t off, uint32_t g, uint32_t r) -> float {
        const uint32_t idx = (phase * 2u + off) * Q4_DIM_STRIPS + g;
        const uint32_t s = idx >> 4;
        const uint32_t lane = idx & 15u;
        return ((const float *)(kDfDynBuf + s * out_stride))[r * 16u + lane];
    };

    // ONE local-bank read for ds_n * [4 phases][16 f32] conv base weights (zero ch0 contention!)
    noc0_read_fast(c.dram_noc0, base_dram + ds0 * 256u, Q4_AUX_L1_ADDR + 0x0000u, ds_n * 256u);
    for (uint32_t i = 0u; i < ds_n; ++i) {
        const uint32_t g = (ds0 + i) * 8u + bank;
        const float *b0 = base_tmp + i * 64u + 0u;
        const float *b1 = base_tmp + i * 64u + 16u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            dyn_fin[(i * 2u + 0u) * Q4_MAX_M + r] = read_dyn(1u, 0u, g, r);
            dyn_fin[(i * 2u + 1u) * Q4_MAX_M + r] = read_dyn(1u, 1u, g, r);
        }
        uint16_t *tb = tile_buf + i * (x_tile_bytes >> 1);
        for (uint32_t r = 0u; r < R; ++r) {
            uint16_t *dst = tb + r * 16u;
            if (r < m_rows) {
                const bool has_prev = ((cmd_rw().flags & 4u) != 0u) ? ((r & 3u) > 0u) : (r > 0u);
                const float d0v = read_dyn(0u, 0u, g, r);
                const float d1v = has_prev ? read_dyn(0u, 1u, g, r) : 0.0f;
                const float *cur_h = h_norm + (i * R + r) * 16u;
                const float *prev_h = has_prev ? (h_norm + (i * R + (r - 1u)) * 16u) : nullptr;
                for (uint32_t k = 0u; k < 16u; ++k) {
                    float v = (b0[k] + d0v) * cur_h[k];
                    if (prev_h != nullptr) v += (b1[k] + d1v) * prev_h[k];
                    dst[k] = fast_f32_to_bf16(v);
                }
            } else {
                for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
            }
        }
        FENCE();
        noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + g * x_tile_bytes,
                      Q4_AUX_L1_ADDR + 0x1000u + i * x_tile_bytes, x_tile_bytes);
    }
    noc0_wait_writes();
    sync_chip_then_root([&]() {
        noc0_mcast_all(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DIM_STRIPS * x_tile_bytes);
    });
}

static void dflash_conv_finish_add(uint32_t base_dram, uint32_t m_rows, uint32_t R) {
    const volatile Q4DecCfg &c = cfg_ro();
    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;

    const auto *src = (const float *)Q4_LOCAL_OUT_ADDR;
    auto *resid = (float *)Q4_X_HC_SHARD_ADDR;
    const auto *dyn_fin = (const float *)(Q4_X_HC_SHARD_ADDR + 0x2000u);
    auto *base_tmp = (float *)(Q4_AUX_L1_ADDR + 0x0000u);

    noc0_read_fast(c.dram_noc0, base_dram + ds0 * 256u, Q4_AUX_L1_ADDR + 0x0000u, ds_n * 256u);
    for (uint32_t i = 0u; i < ds_n; ++i) {
        const float *b0 = base_tmp + i * 64u + 32u;
        const float *b1 = base_tmp + i * 64u + 48u;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const bool has_prev = ((cmd_rw().flags & 4u) != 0u) ? ((r & 3u) > 0u) : (r > 0u);
            const float d0v = dyn_fin[(i * 2u + 0u) * Q4_MAX_M + r];
            const float d1v = has_prev ? dyn_fin[(i * 2u + 1u) * Q4_MAX_M + r] : 0.0f;
            const float *cur_s = src + (i * R + r) * 16u;
            const float *prev_s = has_prev ? (src + (i * R + (r - 1u)) * 16u) : nullptr;
            float *dst = resid + (i * R + r) * 16u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                float v = (b0[k] + d0v) * cur_s[k];
                if (prev_s != nullptr) v += (b1[k] + d1v) * prev_s[k];
                dst[k] += v;
            }
        }
    }
}

static inline void dflash_qknorm_rope_128(float *vec, const float *w, const volatile float *cs, const volatile float *sn) {
    float ss = 0.0f;
    for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) ss += vec[d] * vec[d];
    const float ir = gl_rv::fast_rsqrt(ss * kInv128 + kRmsEps);
    for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) vec[d] = vec[d] * ir * w[d];
    for (uint32_t d = 0u; d < 64u; ++d) {
        const float x1 = vec[d], x2 = vec[64u + d];
        const float c0 = cs[d], s0 = sn[d];
        vec[d] = x1 * c0 - x2 * s0;
        vec[64u + d] = x2 * c0 + x1 * s0;
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dflash_append_ctx() {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const volatile Q4DflashDesc &df = dflash_ro();
    const uint32_t t0 = wall_clock();
    const uint32_t c_rows = cmd.num_rows;
    const uint32_t R = (c_rows == 1u) ? 1u : 8u;
    const uint32_t bank = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;

    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;

    // 1. Project 5 target taps via fc.0..fc.4 -> accumulate FP32 into Q4_X_HC_SHARD_ADDR
    const bool from_b32 = (cmd.flags & 1u) != 0u;
    const bool from_pf  = (cmd.flags & 2u) != 0u;
    const uint32_t row_off = (from_b32 || from_pf) ? cmd.seq_len[0] : 0u;
    for (uint32_t t = 0u; t < 5u; ++t) {
        const uint32_t tap_base = c.scratch_dram_addr +
                                  (from_pf ? (Q4_PF_TAPS_BASE + t * Q4_PF_TAP_STRIDE)
                                           : (from_b32 ? (Q4_DSCR_B32_TAPS + t * Q4_DSCR_B32_TAP_STRIDE)
                                                       : (Q4_DSCR_TAPS + t * Q4_DSCR_TAP_STRIDE)));
        auto *tile_buf = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
        auto *f32_tmp = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t g = (ds0 + i) * 8u + bank;
            uint16_t *tb = tile_buf + i * (x_tile_bytes >> 1);
            for (uint32_t r = 0u; r < R; ++r) {
                uint16_t *dst = tb + r * 16u;
                if (r < c_rows) {
                    noc0_read_fast(ch0, tap_base + ((row_off + r) * Q4_DIM + g * 16u) * 4u, Q4_AUX_L1_ADDR + 0x0000u, 64u);
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = gl_rv::f32_to_bf16(f32_tmp[k]);
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                }
            }
            FENCE();
            noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + g * x_tile_bytes,
                          Q4_AUX_L1_ADDR + 0x1000u + i * x_tile_bytes, x_tile_bytes);
        }
        noc0_wait_writes();
        sync_chip_then_root([&]() {
            noc0_mcast_all(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DIM_STRIPS * x_tile_bytes);
        });

        run_mvmul_range(c.dram_noc0, df.fc_dram[t], ds0, ds1, Q4_DIM >> 4, Q4_DIM * 17u, Q4_WFMT_BFP8, R);
        auto *resid = (float *)Q4_X_HC_SHARD_ADDR;
        const auto *out = (const float *)Q4_LOCAL_OUT_ADDR;
        const uint32_t nf = ds_n * R * 16u;
        if (t == 0u) {
            for (uint32_t k = 0u; k < nf; ++k) resid[k] = out[k];
        } else {
            for (uint32_t k = 0u; k < nf; ++k) resid[k] += out[k];
        }
        sync_chip();
    }

    // 2. hidden_norm -> BF16 ctx in Q4_X_ACT_ADDR (constant across all 5 drafter layers!)
    dflash_rmsnorm((const float *)Q4_X_HC_SHARD_ADDR, df.hidden_norm_dram, c_rows, R, nullptr);

    // 3. For each drafter layer 0..4: K/V proj (strips 16..20 of qkv_dram = 4 spb) -> k_norm + RoPE -> KV ring!
    constexpr uint32_t kDfRaw0 = Q4_X_ACT_ADDR + 0x24000u; // 8 * 512 B = 4 KiB
    constexpr uint32_t kDfRaw1 = Q4_X_ACT_ADDR + 0x25000u; // 8 * 512 B = 4 KiB
    const uint32_t out_stride = R * 64u;
    uint32_t k0 = 0u, k1 = 0u;
    my_bank_range(4u, k0, k1);

    for (uint32_t dl = 0u; dl < df.num_layers; ++dl) {
        const volatile Q4DflashLayerDesc &DL = df.layers[dl];
        run_mvmul_range(c.dram_noc0, DL.qkv_dram, 16u + k0, 16u + k1, Q4_DIM >> 4, Q4_DIM * 17u, Q4_WFMT_BFP8, R);
        for (uint32_t i = 0u; i < (k1 - k0); ++i) {
            const uint32_t g_rel = (k0 + i) * 8u + bank; // 0..31: K=0..15, V=16..31
            const uint32_t src_l1 = Q4_LOCAL_OUT_ADDR + i * out_stride;
            if (g_rel < 16u) {
                const uint32_t hk = g_rel >> 3;
                noc0_write_nb(c.all_coords[hk], kDfRaw0 + (g_rel & 7u) * out_stride, src_l1, out_stride);
            } else {
                const uint32_t hk = (g_rel - 16u) >> 3;
                noc0_write_nb(c.all_coords[hk], kDfRaw1 + (g_rel & 7u) * out_stride, src_l1, out_stride);
            }
        }
        noc0_wait_writes();
        sync_chip();

        if (rank < Q4_DF_KV_HEADS) {
            const uint32_t hk = rank;
            auto *kn_w = (float *)(Q4_AUX_L1_ADDR + 0x0000u);
            noc0_read_fast(ch0, DL.k_norm_dram, Q4_AUX_L1_ADDR + 0x0000u, Q4_DF_HDIM * 4u);
            auto *tmp_k = (float *)(Q4_AUX_L1_ADDR + 0x0400u);
            auto *tmp_v = (float *)(Q4_AUX_L1_ADDR + 0x0600u);
            // 64B-strided L1 staging so (src % 64) == (dst % 64) for GDDR6 32B writes!
            constexpr uint32_t kDfStgK = Q4_KV_SCRATCH_ADDR;         // 8 * 64 B = 512 B
            constexpr uint32_t kDfStgV = Q4_KV_SCRATCH_ADDR + 512u;  // 8 * 64 B = 512 B
            const uint32_t ring_base = df.kv_ring_base + cmd.slot_id[0] * df.kv_ring_slot_stride + dl * Q4_DF_LAYER_KV_BYTES;
            const uint32_t dst_noc1 = c.dram_ch_noc1[hk];

            for (uint32_t r = 0u; r < c_rows; ++r) {
                for (uint32_t s = 0u; s < 8u; ++s) {
                    const auto *sk = (const float *)(kDfRaw0 + s * out_stride) + r * 16u;
                    const auto *sv = (const float *)(kDfRaw1 + s * out_stride) + r * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        tmp_k[s * 16u + k] = sk[k];
                        tmp_v[s * 16u + k] = sv[k];
                    }
                }
                dflash_qknorm_rope_128(tmp_k, kn_w, cmd.rope_cos[r], cmd.rope_sin[r]);
                const uint32_t slot_p = cmd.pos[r] & (Q4_DF_RING_SIZE - 1u);
                const uint32_t blk = slot_p >> 6;
                const uint32_t tok = slot_p & 63u;
                const uint32_t ks  = tok >> 4;
                const uint32_t kr  = tok & 15u;
                const uint32_t al64 = (kr & 1u) * 32u;

                uint32_t wr_i = PHYS_RD32(kNoc1WrAck);
                if (tok == 0u) {
                    auto *zb = (uint32_t *)Q4_W_RING_ADDR;
                    for (uint32_t zi = 0u; zi < 4096u; ++zi) zb[zi] = 0u;
                    FENCE();
                    noc1_write_nb(dst_noc1, ring_base + 524288u + blk * 16384u, Q4_W_RING_ADDR, 16384u, wr_i, hk);
                    noc1_wait_writes(wr_i);
                }
                for (uint32_t ds = 0u; ds < 8u; ++ds) {
                    auto *kp = (uint16_t *)(kDfStgK + ds * 64u + al64);
                    auto *vp = (uint16_t *)(kDfStgV + ds * 64u + al64);
                    for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                        kp[c0 + 0u] = fast_f32_to_bf16(tmp_k[ds * 16u + c0 + 0u]);
                        kp[c0 + 1u] = fast_f32_to_bf16(tmp_k[ds * 16u + c0 + 1u]);
                        kp[c0 + 2u] = fast_f32_to_bf16(tmp_k[ds * 16u + c0 + 2u]);
                        kp[c0 + 3u] = fast_f32_to_bf16(tmp_k[ds * 16u + c0 + 3u]);
                        vp[c0 + 0u] = fast_f32_to_bf16(tmp_v[ds * 16u + c0 + 0u]);
                        vp[c0 + 1u] = fast_f32_to_bf16(tmp_v[ds * 16u + c0 + 1u]);
                        vp[c0 + 2u] = fast_f32_to_bf16(tmp_v[ds * 16u + c0 + 2u]);
                        vp[c0 + 3u] = fast_f32_to_bf16(tmp_v[ds * 16u + c0 + 3u]);
                    }
                }
                FENCE();
                const uint32_t k_blk_dram = ring_base + blk * 16384u + ks * 4096u;
                const uint32_t v_blk_dram = ring_base + 524288u + blk * 16384u;
                for (uint32_t ds = 0u; ds < 8u; ++ds) {
                    noc1_write_nb(dst_noc1, k_blk_dram + ds * 512u + kr * 32u, kDfStgK + ds * 64u + al64, 32u, wr_i, hk);
                    noc1_write_nb(dst_noc1, v_blk_dram + ds * 2048u + tok * 32u, kDfStgV + ds * 64u + al64, 32u, wr_i, hk);
                }
                noc1_wait_writes(wr_i);
            }
        }
        sync_chip();
    }
    if (rank == 0u) cmd_rw().dev_cycles = wall_clock() - t0;
}

struct alignas(16) Q4DfPartial {
    float m;
    float l;
    float pad0;
    float pad1;
    float o[Q4_DF_HDIM];
};

static inline void df_scan_1q(const float *q, const uint16_t *k_bf16, const uint16_t *v_bf16, uint32_t nt,
                              Q4DfPartial &st) {
    for (uint32_t t = 0u; t < nt; ++t) {
        const uint16_t *kp = k_bf16 + t * Q4_DF_HDIM;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t d = 0u; d < Q4_DF_HDIM; d += 4u) {
            s0 += q[d + 0u] * gl_rv::bf16_to_f32(kp[d + 0u]);
            s1 += q[d + 1u] * gl_rv::bf16_to_f32(kp[d + 1u]);
            s2 += q[d + 2u] * gl_rv::bf16_to_f32(kp[d + 2u]);
            s3 += q[d + 3u] * gl_rv::bf16_to_f32(kp[d + 3u]);
        }
        const float sc = ((s0 + s1) + (s2 + s3)) * kDfAttnScale;
        const uint16_t *vp = v_bf16 + t * Q4_DF_HDIM;
        if (sc > st.m) {
            const float a = gl_rv::fast_expf(st.m - sc);
            st.l = st.l * a + 1.0f;
            st.m = sc;
            for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) st.o[d] = st.o[d] * a + gl_rv::bf16_to_f32(vp[d]);
        } else {
            const float w = gl_rv::fast_expf(sc - st.m);
            st.l += w;
            for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) st.o[d] += gl_rv::bf16_to_f32(vp[d]) * w;
        }
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void dflash_run_attention(const volatile Q4DflashLayerDesc &DL, uint32_t dl, uint32_t m_rows,
                                                   uint32_t R, uint32_t ctx_len) {
    const volatile Q4DecCfg &c = cfg_ro();
    const volatile Q4DecCmd &cmd = cmd_rw();
    const volatile Q4DflashDesc &df = dflash_ro();
    const uint32_t bank = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t out_stride = R * 64u;
    const uint32_t x_tile_bytes = (R == 1u) ? 32u : 256u;

    constexpr uint32_t kDfRaw0   = Q4_X_ACT_ADDR + 0x24000u; // 4 KiB
    constexpr uint32_t kDfRaw1   = Q4_X_ACT_ADDR + 0x25000u; // 4 KiB
    constexpr uint32_t kDfQTile  = Q4_X_ACT_ADDR + 0x26000u; // 2 KiB: [8 tiles][8 rows][16 BF16]
    constexpr uint32_t kDfP      = Q4_X_ACT_ADDR + 0x26800u; // 1 KiB: [4 tiles][8 rows][16 BF16]
    constexpr uint32_t kDfSelfK  = Q4_X_ACT_ADDR + 0x27000u; // 4 KiB: [1 strip][8 tiles][16 rows][16 BF16] BF16_T
    constexpr uint32_t kDfSelfV  = Q4_X_ACT_ADDR + 0x28000u; // 16 KiB: [8 strips][4 tiles][16 rows][16 BF16] BF16_NT
    constexpr uint32_t kDfFaRecv = Q4_W_RING_ADDR + 0x20000u;// 7 * 8 * 528 = 29.6 KiB

    uint32_t q0 = 0u, q1 = 0u;
    my_bank_range(Q4_DF_QKV_SPB, q0, q1);
    run_mvmul_range(c.dram_noc0, DL.qkv_dram, q0, q1, Q4_DIM >> 4, Q4_DIM * 17u, Q4_WFMT_BFP8, R);
    for (uint32_t i = 0u; i < (q1 - q0); ++i) {
        const uint32_t g = (q0 + i) * 8u + bank;
        const uint32_t src_l1 = Q4_LOCAL_OUT_ADDR + i * out_stride;
        if (g < 128u) {
            noc0_write_nb(c.all_coords[g >> 3], kDfRaw0 + (g & 7u) * out_stride, src_l1, out_stride);
        } else if (g < 144u) {
            noc0_write_nb(c.all_coords[16u + ((g - 128u) >> 3)], kDfRaw0 + (g & 7u) * out_stride, src_l1, out_stride);
        } else {
            noc0_write_nb(c.all_coords[16u + ((g - 144u) >> 3)], kDfRaw1 + (g & 7u) * out_stride, src_l1, out_stride);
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

    const bool two_slot = (cmd.flags & 4u) != 0u;
    const uint32_t max_ctx = (two_slot && cmd.seq_len[1] > ctx_len) ? cmd.seq_len[1] : ctx_len;
    const uint32_t cs_min0 = cmd.seq_len[2];
    const uint32_t cs_min1 = two_slot ? cmd.seq_len[3] : cs_min0;
    const uint32_t cs_min  = (two_slot && cs_min1 < cs_min0) ? cs_min1 : cs_min0;
    uint32_t ctx_start = (max_ctx > Q4_DF_RING_SIZE) ? (max_ctx - Q4_DF_RING_SIZE) : 0u;
    if (cs_min > ctx_start) ctx_start = cs_min;
    const uint32_t n_ctx = (max_ctx > ctx_start) ? (max_ctx - ctx_start) : 0u;
    const uint32_t blk_lo = (n_ctx > 0u) ? (ctx_start >> 6) : 0u;
    const uint32_t blk_hi = (n_ctx > 0u) ? ((max_ctx - 1u) >> 6) : 0u;
    const uint32_t n_blks = (n_ctx > 0u) ? (blk_hi - blk_lo + 1u) : 0u;
    const uint32_t n_sp = (n_blks <= 1u) ? 1u : ((n_blks < 7u) ? n_blks : 7u); // 16..112 cores!

    if (rank < Q4_DF_Q_HEADS) {
        auto *qn_w = (float *)Q4_AUX_L1_ADDR;
        auto *q_tmp = (float *)(Q4_AUX_L1_ADDR + 0x0400u);
        auto *qt = (uint16_t *)kDfQTile;
        noc0_read_fast(c.dram_noc0, DL.q_norm_dram, Q4_AUX_L1_ADDR, Q4_DF_HDIM * 4u);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            unpack_8(kDfRaw0, r, q_tmp);
            dflash_qknorm_rope_128(q_tmp, qn_w, cmd.rope_cos[r], cmd.rope_sin[r]);
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                uint16_t *dst = qt + (ds * 8u + r) * 16u;
                for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                    dst[c0 + 0u] = fast_f32_to_bf16(q_tmp[ds * 16u + c0 + 0u]);
                    dst[c0 + 1u] = fast_f32_to_bf16(q_tmp[ds * 16u + c0 + 1u]);
                    dst[c0 + 2u] = fast_f32_to_bf16(q_tmp[ds * 16u + c0 + 2u]);
                    dst[c0 + 3u] = fast_f32_to_bf16(q_tmp[ds * 16u + c0 + 3u]);
                }
            }
        }
        for (uint32_t r = m_rows; r < 8u; ++r) {
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                auto *dst32 = (uint32_t *)(qt + (ds * 8u + r) * 16u);
                for (uint32_t k = 0u; k < 8u; ++k) dst32[k] = 0u;
            }
        }
        FENCE();
        if (n_sp > 1u) {
            for (uint32_t p = 1u; p < n_sp; ++p) {
                noc0_write_nb(c.all_coords[rank + p * 16u], kDfQTile, kDfQTile, 2048u);
            }
            noc0_wait_writes();
        }
    } else if (rank < Q4_DF_Q_HEADS + Q4_DF_KV_HEADS) {
        const uint32_t hk = rank - Q4_DF_Q_HEADS;
        auto *kn_w = (float *)Q4_AUX_L1_ADDR;
        noc0_read_fast(c.dram_noc0, DL.k_norm_dram, Q4_AUX_L1_ADDR, Q4_DF_HDIM * 4u);
        auto *tmp_k = (float *)(Q4_AUX_L1_ADDR + 0x0400u);
        auto *tmp_v = (float *)(Q4_AUX_L1_ADDR + 0x0600u);
        auto *sk = (uint16_t *)kDfSelfK;
        auto *sv = (uint16_t *)kDfSelfV; // local 4 KiB packed [8 ds][16 r][16 c0]
        for (uint32_t z = 0u; z < 1024u; ++z) {
            ((uint32_t *)kDfSelfK)[z] = 0u;
            ((uint32_t *)kDfSelfV)[z] = 0u;
        }
        for (uint32_t r = 0u; r < m_rows; ++r) {
            unpack_8(kDfRaw0, r, tmp_k);
            dflash_qknorm_rope_128(tmp_k, kn_w, cmd.rope_cos[r], cmd.rope_sin[r]);
            unpack_8(kDfRaw1, r, tmp_v);
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                uint16_t *kp = sk + (ds * 16u + r) * 16u;
                uint16_t *vp = sv + (ds * 16u + r) * 16u;
                for (uint32_t c0 = 0u; c0 < 16u; c0 += 4u) {
                    kp[c0 + 0u] = fast_f32_to_bf16(tmp_k[ds * 16u + c0 + 0u]);
                    kp[c0 + 1u] = fast_f32_to_bf16(tmp_k[ds * 16u + c0 + 1u]);
                    kp[c0 + 2u] = fast_f32_to_bf16(tmp_k[ds * 16u + c0 + 2u]);
                    kp[c0 + 3u] = fast_f32_to_bf16(tmp_k[ds * 16u + c0 + 3u]);
                    vp[c0 + 0u] = fast_f32_to_bf16(tmp_v[ds * 16u + c0 + 0u]);
                    vp[c0 + 1u] = fast_f32_to_bf16(tmp_v[ds * 16u + c0 + 1u]);
                    vp[c0 + 2u] = fast_f32_to_bf16(tmp_v[ds * 16u + c0 + 2u]);
                    vp[c0 + 3u] = fast_f32_to_bf16(tmp_v[ds * 16u + c0 + 3u]);
                }
            }
        }
        FENCE();
        for (uint32_t gq = 0u; gq < 8u; ++gq) {
            const uint32_t dst_c = c.all_coords[hk * 8u + gq];
            noc0_write_nb(dst_c, kDfSelfK, kDfSelfK, 4096u);
            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                noc0_write_nb(dst_c, kDfSelfV + ds * 2048u, kDfSelfV + ds * 512u, 512u);
            }
        }
        noc0_wait_writes();
    }
    sync_chip();

    if (rank < n_sp * Q4_DF_Q_HEADS) {
        const uint32_t qh = rank & 15u;
        const uint32_t part = rank >> 4;
        const uint32_t hk = qh >> 3;
        auto *sts = (Q4DfPartial *)Q4_AUX_L1_ADDR;
        for (uint32_t r = 0u; r < m_rows; ++r) {
            sts[r].m = -1e30f;
            sts[r].l = 0.0f;
            for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) sts[r].o[d] = 0.0f;
        }
        const uint32_t src_noc0 = c.dram_ch_noc0[hk];
        auto *p_bf16 = (uint16_t *)kDfP;
        bool has_any[Q4_MAX_M]{};

        // Helper: online softmax + FPU P@V accumulate for a block of n_ks strips (<= 64 tokens)
        auto finish_blk_pv = [&](uint32_t v_src_coord, uint32_t v_dram, uint32_t n_ks,
                                 const uint32_t lo_t[Q4_MAX_M], const uint32_t hi_t[Q4_MAX_M]) {
            const auto *s_out = (const float *)Q4_LOCAL_OUT_ADDR;
            float alpha_r[Q4_MAX_M];
            bool any_valid = false;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const uint32_t lo = lo_t[r], hi = hi_t[r];
                if (lo >= hi) {
                    alpha_r[r] = 1.0f;
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        auto *pd32 = (uint32_t *)(p_bf16 + (ks * 8u + r) * 16u);
                        for (uint32_t k = 0u; k < 8u; ++k) pd32[k] = 0u;
                    }
                    continue;
                }
                any_valid = true;
                float blk_max = -1e30f;
                for (uint32_t ks = 0u; ks < n_ks; ++ks) {
                    const uint32_t k0 = ks * 16u;
                    const uint32_t a0 = (lo > k0) ? (lo - k0) : 0u;
                    const uint32_t a1 = (hi < k0 + 16u) ? ((hi > k0) ? (hi - k0) : 0u) : 16u;
                    if (a0 >= a1) continue;
                    const float *sr = s_out + (ks * 8u + r) * 16u;
                    for (uint32_t kr = a0; kr < a1; ++kr) {
                        const float sc = sr[kr] * kDfAttnScale;
                        if (sc > blk_max) blk_max = sc;
                    }
                }
                const bool first = !has_any[r];
                const float m_new = first ? blk_max : ((blk_max > sts[r].m) ? blk_max : sts[r].m);
                const float alpha = first ? 0.0f : gl_rv::fast_expf(sts[r].m - m_new);
                alpha_r[r] = alpha;
                float l_cur = first ? 0.0f : (sts[r].l * alpha);
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    uint16_t *pd = p_bf16 + (ks * 8u + r) * 16u;
                    const uint32_t k0 = ks * 16u;
                    const uint32_t a0 = (ks < n_ks && lo > k0) ? (lo - k0) : 0u;
                    const uint32_t a1 = (ks < n_ks) ? ((hi < k0 + 16u) ? ((hi > k0) ? (hi - k0) : 0u) : 16u) : 0u;
                    if (a0 >= a1) {
                        auto *pd32 = (uint32_t *)pd;
                        for (uint32_t k = 0u; k < 8u; ++k) pd32[k] = 0u;
                    } else {
                        for (uint32_t kr = 0u; kr < a0; ++kr) pd[kr] = 0u;
                        const float *sr = s_out + (ks * 8u + r) * 16u;
                        for (uint32_t kr = a0; kr < a1; ++kr) {
                            const float p = gl_rv::fast_expf(sr[kr] * kDfAttnScale - m_new);
                            l_cur += p;
                            pd[kr] = fast_f32_to_bf16(p);
                        }
                        for (uint32_t kr = a1; kr < 16u; ++kr) pd[kr] = 0u;
                    }
                }
                sts[r].m = m_new;
                sts[r].l = l_cur;
                has_any[r] = true;
            }
            for (uint32_t r = m_rows; r < 8u; ++r) {
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    auto *pd32 = (uint32_t *)(p_bf16 + (ks * 8u + r) * 16u);
                    for (uint32_t k = 0u; k < 8u; ++k) pd32[k] = 0u;
                }
            }
            if (!any_valid) return;
            FENCE();
            run_mvmul_range(v_src_coord, v_dram, 0u, 8u, 4u, 2048u, Q4_WFMT_BF16_NT, 8u, kDfP, Q4_LOCAL_OUT_ADDR);
            const auto *do_out = (const float *)Q4_LOCAL_OUT_ADDR;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                if (lo_t[r] >= hi_t[r]) continue;
                const float a = alpha_r[r];
                for (uint32_t ds = 0u; ds < 8u; ++ds) {
                    float *oa = sts[r].o + ds * 16u;
                    const float *src = do_out + (ds * 8u + r) * 16u;
                    if (a == 0.0f) {
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            oa[k + 0u] = src[k + 0u]; oa[k + 1u] = src[k + 1u];
                            oa[k + 2u] = src[k + 2u]; oa[k + 3u] = src[k + 3u];
                        }
                    } else {
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            oa[k + 0u] = oa[k + 0u] * a + src[k + 0u];
                            oa[k + 1u] = oa[k + 1u] * a + src[k + 1u];
                            oa[k + 2u] = oa[k + 2u] * a + src[k + 2u];
                            oa[k + 3u] = oa[k + 3u] * a + src[k + 3u];
                        }
                    }
                }
            }
        };

        // 1. Context KV ring blocks on Tensix FPU!
        const uint32_t n_sg = two_slot ? 2u : 1u;
        for (uint32_t sg = 0u; sg < n_sg; ++sg) {
            const uint32_t cl_sg = two_slot ? cmd.seq_len[sg] : ctx_len;
            uint32_t cs_sg = (cl_sg > Q4_DF_RING_SIZE) ? (cl_sg - Q4_DF_RING_SIZE) : 0u;
            const uint32_t cs_floor = cmd.seq_len[2u + sg];
            if (cs_floor > cs_sg) cs_sg = cs_floor;
            const uint32_t nc_sg = (cl_sg > cs_sg) ? (cl_sg - cs_sg) : 0u;
            if (nc_sg == 0u) continue;
            const uint32_t bl_sg = cs_sg >> 6;
            const uint32_t bh_sg = (cl_sg - 1u) >> 6;
            const uint32_t r_lo = two_slot ? (sg * 4u) : 0u;
            const uint32_t r_hi = two_slot ? (r_lo + 4u) : m_rows;
            const uint32_t rb_sg = df.kv_ring_base + cmd.slot_id[sg] * df.kv_ring_slot_stride + dl * Q4_DF_LAYER_KV_BYTES;
            for (uint32_t lb = bl_sg + part; lb <= bh_sg; lb += n_sp) {
                const uint32_t blk_start = lb << 6;
                const uint32_t blk_end = blk_start + 64u;
                const uint32_t v_lo = (blk_start > cs_sg) ? blk_start : cs_sg;
                const uint32_t v_hi = (blk_end < cl_sg) ? blk_end : cl_sg;
                const uint32_t n_ks = ((v_hi - blk_start) + 15u) >> 4;
                const uint32_t ring_blk = lb & 31u;
                run_mvmul_range(src_noc0, rb_sg + ring_blk * 16384u, 0u, n_ks, 8u, 4096u,
                                Q4_WFMT_BF16_T, 8u, kDfQTile, Q4_LOCAL_OUT_ADDR);
                uint32_t lo_t[Q4_MAX_M], hi_t[Q4_MAX_M];
                for (uint32_t r = 0u; r < m_rows; ++r) {
                    if (r < r_lo || r >= r_hi) {
                        lo_t[r] = 0u; hi_t[r] = 0u;
                    } else {
                        const uint32_t q_pos = cmd.pos[r];
                        const uint32_t wlo = (q_pos >= Q4_DF_RING_SIZE) ? (q_pos - Q4_DF_RING_SIZE + 1u) : 0u;
                        const uint32_t lo = (v_lo > wlo) ? v_lo : wlo;
                        lo_t[r] = (lo < v_hi) ? (lo - blk_start) : 0u;
                        hi_t[r] = (lo < v_hi) ? (v_hi - blk_start) : 0u;
                    }
                }
                finish_blk_pv(src_noc0, rb_sg + 524288u + ring_blk * 16384u, n_ks, lo_t, hi_t);
            }
        }

        // 2. Self-block (m_rows=8 draft tokens) on part == 0 via Tensix FPU from local L1!
        if (part == 0u) {
            run_mvmul_range(c.my_noc0, kDfSelfK, 0u, 1u, 8u, 4096u, Q4_WFMT_BF16_T, 8u, kDfQTile, Q4_LOCAL_OUT_ADDR);
            uint32_t lo_t[Q4_MAX_M], hi_t[Q4_MAX_M];
            for (uint32_t r = 0u; r < m_rows; ++r) {
                lo_t[r] = two_slot ? (r & ~3u) : 0u;
                hi_t[r] = two_slot ? ((r & ~3u) + 4u) : m_rows;
            }
            finish_blk_pv(c.my_noc0, kDfSelfV, 1u, lo_t, hi_t);
        }
        FENCE();
        if (n_sp == 1u) {
            auto *tbuf = (uint16_t *)Q4_LOCAL_OUT_ADDR;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                const float inv_l = (sts[r].l > 0.0f) ? gl_rv::fast_rcp(sts[r].l) : 0.0f;
                for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) sts[r].o[d] *= inv_l;
            }
            for (uint32_t t = 0u; t < 8u; ++t) {
                for (uint32_t r = 0u; r < R; ++r) {
                    uint16_t *dst = tbuf + (t * R + r) * 16u;
                    if (r < m_rows) {
                        const float *op = sts[r].o + t * 16u;
                        for (uint32_t k = 0u; k < 16u; k += 4u) {
                            dst[k + 0u] = fast_f32_to_bf16(op[k + 0u]);
                            dst[k + 1u] = fast_f32_to_bf16(op[k + 1u]);
                            dst[k + 2u] = fast_f32_to_bf16(op[k + 2u]);
                            dst[k + 3u] = fast_f32_to_bf16(op[k + 3u]);
                        }
                    } else {
                        auto *dst32 = (uint32_t *)dst;
                        for (uint32_t k = 0u; k < 8u; ++k) dst32[k] = 0u;
                    }
                }
            }
            FENCE();
            noc0_write_sync(c.core0_noc0, Q4_X_ACT_ADDR + (rank * 8u) * x_tile_bytes, Q4_LOCAL_OUT_ADDR,
                            8u * x_tile_bytes);
        } else {
            noc0_write_sync(c.all_coords[qh], kDfFaRecv + part * (Q4_MAX_M * sizeof(Q4DfPartial)),
                            Q4_AUX_L1_ADDR, m_rows * sizeof(Q4DfPartial));
        }
    }
    if (n_sp > 1u) {
        sync_chip();
        if (rank < Q4_DF_Q_HEADS) {
            auto *tbuf = (uint16_t *)Q4_AUX_L1_ADDR;
            auto *o_rows = (float *)Q4_LOCAL_OUT_ADDR;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                float m_tot = -1e30f, l_tot = 0.0f;
                float *o_tot = o_rows + r * Q4_DF_HDIM;
                for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) o_tot[d] = 0.0f;
                for (uint32_t p = 0u; p < n_sp; ++p) {
                    const auto *fp = (const Q4DfPartial *)(kDfFaRecv + (p * Q4_MAX_M + r) * sizeof(Q4DfPartial));
                    if (fp->l == 0.0f) continue;
                    if (fp->m > m_tot) {
                        const float a = gl_rv::fast_expf(m_tot - fp->m);
                        l_tot = l_tot * a + fp->l;
                        for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) o_tot[d] = o_tot[d] * a + fp->o[d];
                        m_tot = fp->m;
                    } else {
                        const float b = gl_rv::fast_expf(fp->m - m_tot);
                        l_tot += fp->l * b;
                        for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) o_tot[d] += fp->o[d] * b;
                    }
                }
                const float inv_l = (l_tot > 0.0f) ? gl_rv::fast_rcp(l_tot) : 0.0f;
                for (uint32_t d = 0u; d < Q4_DF_HDIM; ++d) o_tot[d] *= inv_l;
            }
            for (uint32_t t = 0u; t < 8u; ++t) {
                for (uint32_t r = 0u; r < R; ++r) {
                    uint16_t *dst = tbuf + (t * R + r) * 16u;
                    if (r < m_rows) {
                        const float *op = o_rows + r * Q4_DF_HDIM + t * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = fast_f32_to_bf16(op[k]);
                    } else {
                        for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                    }
                }
            }
            FENCE();
            noc0_write_sync(c.core0_noc0, Q4_X_ACT_ADDR + (rank * 8u) * x_tile_bytes, Q4_AUX_L1_ADDR,
                            8u * x_tile_bytes);
        }
    }
    sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DIM_STRIPS * x_tile_bytes);
}

[[gnu::noinline, gnu::optimize("Os")]] static void run_dflash_step() {
    const volatile Q4DecCfg &c = cfg_ro();
    volatile Q4DecCmd &cmd = cmd_rw();
    const volatile Q4DflashDesc &df = dflash_ro();
    const uint32_t t0 = wall_clock();
    const uint32_t m_rows = cmd.num_rows; // 8 = 1 anchor + 7 masks
    const uint32_t R = 8u;
    const uint32_t bank = c.dram_bank;
    const uint32_t rank = c.core_rank;
    const uint32_t ch0 = c.dram_ch_noc0[0];
    const uint32_t ch0_w = c.dram_ch_noc1[0];
    const uint32_t ctx_len = cmd.seq_len[0];

    uint32_t ds0 = 0u, ds1 = 0u;
    my_bank_range(Q4_DIM_SPB, ds0, ds1);
    const uint32_t ds_n = ds1 - ds0;

    if (rank == 0u) {
        noc0_read_fast(ch0, c.scratch_dram_addr + Q4_DSCR_X_IN, Q4_W_RING_ADDR, m_rows * Q4_DIM * 4u);
        noc0_mcast_all(Q4_W_RING_ADDR, Q4_W_RING_ADDR, m_rows * Q4_DIM * 4u);
    }
    // Zero kDfSelfV (16 KiB) ONCE per draft step on Q-head leaders so tiles 1..3 are guaranteed 0.0f!
    if (rank < Q4_DF_Q_HEADS) {
        auto *z = (uint32_t *)(Q4_X_ACT_ADDR + 0x28000u);
        for (uint32_t i = 0u; i < 4096u; ++i) z[i] = 0u;
    }
    sync_chip();
    {
        auto *resid = (float *)Q4_X_HC_SHARD_ADDR;
        const auto *emb = (const float *)Q4_W_RING_ADDR;
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t g = (ds0 + i) * 8u + bank;
            for (uint32_t r = 0u; r < R; ++r) {
                float *dst = resid + (i * R + r) * 16u;
                if (r < m_rows) {
                    const float *src = emb + r * Q4_DIM + g * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = src[k];
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0.0f;
                }
            }
        }
    }

    uint32_t df_c0 = 0u, df_c1 = 0u, df_c2 = 0u, df_c3 = 0u, df_c4 = 0u;
    for (uint32_t dl = 0u; dl < df.num_layers; ++dl) {
        const volatile Q4DflashLayerDesc &DL = df.layers[dl];
        const uint32_t td0 = wall_clock();
        dflash_rmsnorm((const float *)Q4_X_HC_SHARD_ADDR, DL.norm_in_dram, m_rows, R,
                       (float *)(Q4_X_HC_SHARD_ADDR + 0x1000u));
        const uint32_t td1 = wall_clock();
        dflash_conv_prepare(DL.attn_conv_proj_dram, DL.attn_conv_base_dram, m_rows, R);
        const uint32_t td2 = wall_clock();
        dflash_run_attention(DL, dl, m_rows, R, ctx_len);
        const uint32_t td3 = wall_clock();
        run_mvmul_range(c.dram_noc0, DL.o_proj_dram, ds0, ds1, Q4_DIM >> 4, Q4_DIM * 17u, Q4_WFMT_BFP8, R);
        dflash_conv_finish_add(DL.attn_conv_base_dram, m_rows, R);
        const uint32_t td4 = wall_clock();

        dflash_rmsnorm((const float *)Q4_X_HC_SHARD_ADDR, DL.norm_post_attn_dram, m_rows, R,
                       (float *)(Q4_X_HC_SHARD_ADDR + 0x1000u));
        const uint32_t td5 = wall_clock();
        dflash_conv_prepare(DL.mlp_conv_proj_dram, DL.mlp_conv_base_dram, m_rows, R);
        const uint32_t td6 = wall_clock();

        uint32_t p0 = 0u, p1 = 0u;
        my_bank_range(Q4_DF_INTER_SPB, p0, p1);
        const uint32_t np = p1 - p0;
        run_mvmul_range(c.dram_noc0, DL.mlp_gu_dram, p0 * 2u, p1 * 2u, Q4_DIM >> 4, Q4_DIM * 17u,
                        Q4_WFMT_BFP8, R, Q4_X_ACT_ADDR, Q4_LOCAL_OUT_ADDR, 2u);
        sync_chip();
        auto *tx_h = (uint16_t *)(Q4_AUX_L1_ADDR + 0x1000u);
        for (uint32_t j = 0u; j < np; ++j) {
            const uint32_t g = (p0 + j) * 8u + bank;
            const auto *g_all = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 0u) * 512u);
            const auto *u_all = (const float *)(Q4_LOCAL_OUT_ADDR + (j * 2u + 1u) * 512u);
            uint16_t *dst_b = tx_h + j * 128u;
            for (uint32_t r = 0u; r < R; ++r) {
                uint16_t *dst = dst_b + r * 16u;
                if (r < m_rows) {
                    const float *gp = g_all + r * 16u;
                    const float *up = u_all + r * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = fast_f32_to_bf16(gp[k] * up[k]);
                } else {
                    for (uint32_t k = 0u; k < 16u; ++k) dst[k] = 0u;
                }
            }
            FENCE();
            noc0_write_nb(c.core0_noc0, Q4_X_ACT_ADDR + g * 256u, Q4_AUX_L1_ADDR + 0x1000u + j * 256u, 256u);
        }
        noc0_wait_writes();
        sync_chip_mcast_dual(Q4_X_ACT_ADDR, Q4_X_ACT_ADDR, Q4_DF_INTER_STRIPS * 256u);

        run_mvmul_range(c.dram_noc0, DL.mlp_down_dram, ds0, ds1, Q4_DF_INTER >> 4, Q4_DF_INTER * 17u, Q4_WFMT_BFP8, R);
        dflash_conv_finish_add(DL.mlp_conv_base_dram, m_rows, R);
        const uint32_t td7 = wall_clock();
        if (rank == 0u) {
            df_c0 += (td1 - td0) + (td5 - td4);
            df_c1 += (td2 - td1) + (td6 - td5);
            df_c2 += (td3 - td2);
            df_c3 += (td4 - td3) + (td7 - td6);
        }
    }
    const uint32_t tlm0 = wall_clock();

    dflash_rmsnorm((const float *)Q4_X_HC_SHARD_ADDR, df.norm_dram, m_rows, R,
                   (float *)(Q4_X_HC_SHARD_ADDR + 0x1000u));
    {
        uint32_t wr_h = PHYS_RD32(kNoc1WrAck);
        for (uint32_t i = 0u; i < ds_n; ++i) {
            const uint32_t g = (ds0 + i) * 8u + bank;
            for (uint32_t r = 0u; r < m_rows; ++r) {
                noc1_write_nb(ch0_w, c.scratch_dram_addr + Q4_DSCR_X_IN + (r * Q4_DIM + g * 16u) * 4u,
                              Q4_X_HC_SHARD_ADDR + 0x1000u + (i * R + r) * 64u, 64u, wr_h, bank & 3u);
            }
        }
        noc1_wait_writes(wr_h);
    }

    if ((cmd.flags & 2u) != 0u) {
        constexpr uint32_t kDraftRows = Q4_MAX_M - 1u; // 7
        auto *top16 = (Q4Top16Entry *)Q4_AUX_L1_ADDR;
        auto *min_val = (float *)(Q4_AUX_L1_ADDR + 0x1000u);
        auto *min_idx = (uint32_t *)(Q4_AUX_L1_ADDR + 0x1040u);
        for (uint32_t dr = 0u; dr < kDraftRows; ++dr) {
            min_val[dr] = -1e30f;
            min_idx[dr] = 0u;
            for (uint32_t k = 0u; k < Q4_DF_TOP_K; ++k) {
                top16[dr * Q4_DF_TOP_K + k].id = 0u;
                top16[dr * Q4_DF_TOP_K + k].val = -1e30f;
            }
        }
        uint32_t ls0 = 0u, ls1 = 0u;
        my_bank_range(Q4_VOCAB_SPB, ls0, ls1);
        const uint32_t df_lmh_dram = (df.lmhead_bfp4_dram != 0u) ? df.lmhead_bfp4_dram : c.lmhead_dram;
        const uint32_t df_lmh_sb   = (df.lmhead_bfp4_dram != 0u) ? (Q4_DIM * 9u) : c.lmhead_sb;
        const uint32_t df_lmh_fmt  = (df.lmhead_bfp4_dram != 0u) ? Q4_WFMT_BFP4 : c.lmhead_fmt;
        for (uint32_t s = ls0; s < ls1; s += 64u) {
            const uint32_t se = (s + 64u < ls1) ? (s + 64u) : ls1;
            run_mvmul_range(c.dram_noc0, df_lmh_dram, s, se, Q4_DIM >> 4, df_lmh_sb, df_lmh_fmt, R);
            volatile Q4Mailbox &m = mb();
            m.cmd = Q4_WCMD_PF_HELPER;
            m.vec_mode = 23u;
            m.x_act_addr = Q4_LOCAL_OUT_ADDR;
            m.out_base_l1 = Q4_AUX_L1_ADDR;
            m.vec_src0 = Q4_AUX_L1_ADDR + 0x1000u;
            m.vec_src1 = Q4_AUX_L1_ADDR + 0x1040u;
            m.w_ring_slots = s;
            m.num_strips = se - s;
            m.w_ring_stride = bank;
            m.num_sub = m_rows;
            m.num_rows = R;
            FENCE();
            const uint32_t seq = ++g_worker_seq;
            m.go = seq;
            FENCE();
            for (uint32_t wrk = 1u; wrk <= 4u; ++wrk) {
                while (m.done[wrk] != seq) { FENCE(); }
            }
            FENCE();
        }
        FENCE();
        constexpr uint32_t kPerCore = kDraftRows * Q4_DF_TOP_K * sizeof(Q4Top16Entry);
        noc1_write_sync(ch0_w, c.scratch_dram_addr + Q4_DSCR_TOP_OUT + rank * kPerCore,
                        Q4_AUX_L1_ADDR, kPerCore, bank & 3u);
    }
    sync_chip();
    if (rank == 0u) {
        const uint32_t tend = wall_clock();
        df_c4 = tend - tlm0;
        cmd.dev_cycles = tend - t0;
        cmd.sub_cycles[0] = df_c0;
        cmd.sub_cycles[1] = df_c1;
        cmd.sub_cycles[2] = df_c2;
        cmd.sub_cycles[3] = df_c3;
        cmd.sub_cycles[4] = df_c4;
    }
}

#include "q4_prefill_impl.h"
#include "q4_b32_impl.h"

} // namespace

extern "C" [[gnu::optimize("Os")]] void brisc_main() {
    disable_dcache_and_sg();
    g_sync_epoch = 0u;
    g_worker_seq = 0u;
    g_mvmul_cfg_key = 0xFFFFFFFFu;
    g_local_ep = 0u;
    for (uint32_t i = 0u; i < 16u; ++i) g_sub_cyc[i] = 0u;
    const volatile Q4DecCfg &c = cfg_ro();
    g_my_noc0 = c.my_noc0;
    g_my_noc1 = c.my_noc1;

    // Clear sync arrival slots on all 8 bank leaders (sub 0..15 + bank 0..7 on Core 0)
    if (c.bank_sub == 0u) {
        for (uint32_t r = 0u; r < 32u; ++r) {
            ((volatile uint32_t *)(Q4_SYNC_ARR_ADDR + r * 16u))[0] = 0u;
        }
    }
    ((volatile uint32_t *)Q4_SYNC_GO_ADDR)[0] = 0u;
    ((volatile uint32_t *)(Q4_SYNC_GO_ADDR + 32u))[0] = 0u;
    ((volatile uint32_t *)(Q4_SYNC_GO_ADDR + 896u))[0] = 0u;
    ((volatile uint32_t *)(Q4_SYNC_GO_ADDR + 912u))[0] = 0u;
    ((volatile uint32_t *)(Q4_SYNC_GO_ADDR + 928u))[0] = 0u;
    ((volatile uint32_t *)(Q4_SYNC_GO_ADDR + 944u))[0] = 0u;
    g_mcast1_ep = 0u;
    g_hc_mc_ep = 0u;
    for (uint32_t kci = 0u; kci < 64u; ++kci) {
        ((volatile uint32_t *)(Q4_SYNC_ARR_ADDR + 0x0400u + kci * 16u))[0] = 0u;
    }
    FENCE();

    boot_workers();
    sync_chip();

    volatile Q4DecCmd &cmd = cmd_rw();
    if (c.core_rank == 0u) {
        cmd.done = 0xCAFEBABEu;
        FENCE();
    }

    uint32_t seen = 0u;
    for (;;) {
        if (c.core_rank == 0u) {
            while (cmd.go == seen) { FENCE(); }
            seen = cmd.go;
            noc0_mcast_all(Q4_CMD_ADDR, Q4_CMD_ADDR, sizeof(Q4DecCmd));
        }
        sync_chip();
        seen = cmd.go;
        const uint32_t op = cmd.cmd;
        if (op == Q4_CMD_STOP) {
            volatile Q4Mailbox &m = mb();
            m.cmd = Q4_WCMD_STOP;
            FENCE();
            const uint32_t seq = ++g_worker_seq;
            m.go = seq;
            FENCE();
            for (uint32_t r = 1u; r <= 4u; ++r) {
                while (m.done[r] != seq) { FENCE(); }
            }
            sync_chip();
            if (c.core_rank == 0u) {
                cmd.done = seen;
                FENCE();
            }
            for (;;) { FENCE(); }
        } else if (op == Q4_CMD_PING) {
            // no-op barrier
        } else if (op == Q4_CMD_RESET_SLOT) {
            run_reset_slot(cmd.reset_slot_id);
        } else if (op == Q4_CMD_DECODE_STEP) {
            run_decode_step();
        } else if (op == Q4_CMD_PREFILL) {
            run_prefill();
        } else if (op == Q4_CMD_COMMIT_VERIFY) {
            if (cmd.num_rows > 1u) {
                for (uint32_t bi = 0u; bi < cmd.num_rows; ++bi) {
                    run_commit_verify(cmd.slot_id[bi], cmd.pos[bi]);
                }
            } else {
                run_commit_verify(cmd.slot_id[0], cmd.reset_slot_id);
            }
        } else if (op == Q4_CMD_DFLASH_APPEND_CTX) {
            run_dflash_append_ctx();
        } else if (op == Q4_CMD_DFLASH_STEP) {
            run_dflash_step();
        } else if (op == Q4_CMD_DECODE_STEP_B32) {
            run_decode_step_b32();
        }
        sync_chip();
        if (c.core_rank == 0u) {
            cmd.done = seen;
            FENCE();
        }
    }
}
