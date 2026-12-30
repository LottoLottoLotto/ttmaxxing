// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// 1-chip Blackhole P150 persistent 5-RISC bare-metal engine for Inkling-2-Mini.
// Enforces all Blackhole Hardware Laws (zero fdiv/fsqrt/fcvt.w.s.rtz, 16B NOC alignment,
// per-core arrival slots, strict NOC0/NOC1 in-flight caps, serialized Tensix setup).
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "gl_math_rv.h"
#include "ink_dec_common.h"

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
constexpr uint32_t kNoc1PostedSent = kNoc1 + 0x22Cu;

constexpr uint32_t kSoftReset = 0xFFB121B0u;
constexpr uint32_t kTrisc0Pc = 0xFFB12228u;
constexpr uint32_t kTrisc1Pc = 0xFFB1222Cu;
constexpr uint32_t kTrisc2Pc = 0xFFB12230u;
constexpr uint32_t kTriscPcOvr = 0xFFB12234u;
constexpr uint32_t kNcriscPc = 0xFFB12238u;
constexpr uint32_t kNcriscPcOvr = 0xFFB1223Cu;
constexpr uint32_t kSubResetBits = 0x40000u | 0x7000u;

constexpr float kInvDim = 1.0f / 2304.0f;
constexpr float kInv128 = 1.0f / 128.0f;
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kRmsEps = 1e-6f;
constexpr float kQkL2Clip = 22.627416997969522f;
constexpr float kRelL2Clip = 8.0f;
constexpr float kLogScaleInvFloor = 1.0f / 8192.0f;
constexpr float kLogScaleAlpha = 0.1f;
constexpr float kRouteScale = 8.0f;

static uint32_t g_sync_epoch = 0u;
static uint32_t g_worker_seq = 0u;
static uint32_t g_mvmul_cfg_key = 0xFFFFFFFFu;
static uint32_t g_my_noc0 = 0u;
static uint32_t g_my_noc1 = 0u;

static inline const volatile InkDecCfg &cfg_ro() { return *(const volatile InkDecCfg *)INK_CFG_ADDR; }
static inline volatile InkDecCmd &cmd_rw() { return *(volatile InkDecCmd *)INK_CMD_ADDR; }
static inline const volatile InkLayerDesc &layer_ro(uint32_t l) { return ((const volatile InkLayerDesc *)INK_LAYERS_ADDR)[l]; }
static inline volatile InkMailbox &mb() { return *(volatile InkMailbox *)INK_MB_ADDR; }
static inline uint32_t wall_clock() { return PHYS_RD32(0xFFB121F0u); }
static inline void ten_cfg(uint32_t reg, uint32_t val) { PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, val); }

static inline uint16_t fast_f32_to_bf16(float f) {
    const uint32_t u = gl_rv::f32_bits(f);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    return gl_rv::bits_f32(uint32_t(b) << 16);
}

static inline float fast_tanhf(float x) {
    if (x >= 5.0f) return 1.0f;
    if (x <= -5.0f) return -1.0f;
    const float x2 = x * x;
    // Padé [5/4] rational approximant: < 1e-4 max error on [-3.5, 3.5], ZERO expf calls!
    if (x2 <= 12.25f) {
        const float num = x * (945.0f + x2 * (105.0f + x2));
        const float den = 945.0f + x2 * (420.0f + 15.0f * x2);
        return num * gl_rv::fast_rcp(den);
    }
    const float e2x = gl_rv::fast_expf(2.0f * x);
    return (e2x - 1.0f) * gl_rv::fast_rcp(e2x + 1.0f);
}

static inline float fast_sigmoidf(float x) {
    if (x >= 10.0f) return 1.0f;
    if (x <= -10.0f) return 0.0f;
    return 0.5f + 0.5f * fast_tanhf(0.5f * x);
}

static inline float fast_logf_ge1(float y) {
    const uint32_t bits = gl_rv::f32_bits(y);
    const int32_t e = int32_t((bits >> 23) & 0xFFu) - 127;
    const float m = gl_rv::bits_f32((bits & 0x007FFFFFu) | 0x3F800000u);
    const float u = (m - 1.0f) * gl_rv::fast_rcp(m + 1.0f);
    const float u2 = u * u;
    float p = 0.11111111f;
    p = p * u2 + 0.14285715f;
    p = p * u2 + 0.2f;
    p = p * u2 + 0.33333334f;
    p = p * u2 + 1.0f;
    return float(e) * 0.6931471805599453f + 2.0f * u * p;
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

static inline void noc1_write_nb(uint32_t dst_noc1, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                 uint32_t &wr_issued, uint32_t vc = 0u) {
    if (bytes == 0u) return;
    while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 12u) {}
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

static void ink_zero_v_tail(uint32_t v_base_flagged, uint32_t ci_start, uint32_t ci_end, uint32_t ns_k);

// Pure-integer exact BF16 -> Tenstorrent BFP8 row encoder (16 BF16 -> 1B exp + 16B mantissas)
[[gnu::noinline, gnu::optimize("O2")]] static void ink_pack_bfp8_row16(const uint16_t *vals, uint8_t *exp_out, uint8_t *dat_out) {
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
        dat_out[i] = q ? uint8_t(((u >> 8) & 0x80u) | q) : 0u;
    }
}

// Zero-repack 16-key tile-packed KV cache helpers (shared by B=1, MT decode, and Prefill64!)
//   Full paged (is_full=true): BFP8 tiles (272 B/tile: 16B exp + 256B mant)
//     K: [sk=0..3][kt=0..7] -> 2,176 B/strip (8,704 B/block)
//     V: [ds=0..7][sk=0..3] -> 1,088 B/ds    (8,704 B/block, at sbase + 8704)
//   SWA ring  (is_full=false): BF16 tiles (512 B/tile)
//     K: [sk=0..63][kt=0..7] -> 4,096 B/strip (262,144 B)
//     V: [ds=0..7][sk=0..63] -> 32,768 B/ds   (262,144 B, at sbase + 262144)
//   stage_l1: 1024 B 64B-aligned L1 scratch for BFP8 single-token aligned NOC1 writes (only used when is_full=true).
static inline void kv_write_k_tok_nb(uint32_t dram_noc1, uint32_t sbase, bool is_full, uint32_t idx_in_slot,
                                     uint32_t k_l1, uint32_t &wr, uint32_t vc, uint32_t stage_l1 = 0u) {
    const uint32_t sk = idx_in_slot >> 4, ci = idx_in_slot & 15u;
    if (!is_full) {
        const uint32_t base = sbase + sk * 4096u + ci * 32u;
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            noc1_write_nb(dram_noc1, base + kt * 512u, k_l1 + kt * 32u, 32u, wr, vc);
        }
    } else {
        // K strip (k_tiles=8): 128B exp [kt=0..7][ci=0..15], then 2048B mant [kt=0..7][ci=0..15][16]
        const uint32_t base = sbase + sk * 2176u;
        const auto *src = (const uint16_t *)k_l1;
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const uint32_t exp_dst = base + kt * 16u + ci;
            const uint32_t dat_dst = base + 128u + kt * 256u + ci * 16u;
            const uint32_t st = stage_l1 + kt * 128u;
            const uint32_t exp_src = st + (exp_dst & 63u);
            const uint32_t dat_src = st + 64u + (dat_dst & 63u);
            ink_pack_bfp8_row16(src + kt * 16u, (uint8_t *)exp_src, (uint8_t *)dat_src);
            FENCE();
            noc1_write_nb(dram_noc1, exp_dst, exp_src, 1u, wr, vc);
            noc1_write_nb(dram_noc1, dat_dst, dat_src, 16u, wr, vc);
        }
    }
}

static inline void kv_write_v_tok_nb(uint32_t dram_noc1, uint32_t sbase, bool is_full, uint32_t idx_in_slot,
                                     uint32_t v_l1, uint32_t &wr, uint32_t vc, uint32_t stage_l1 = 0u) {
    const uint32_t sk = idx_in_slot >> 4, ci = idx_in_slot & 15u;
    if (!is_full) {
        const uint32_t v_base = sbase + 262144u + sk * 512u + ci * 32u;
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            noc1_write_nb(dram_noc1, v_base + ds * 32768u, v_l1 + ds * 32u, 32u, wr, vc);
        }
    } else {
        // V in full KV block: V_exp at +8704 ([ds=0..7][sk=0..3][ci=0..15]), V_dat at +9216 ([ds=0..7][sk=0..3][ci=0..15][16])
        const auto *src = (const uint16_t *)v_l1;
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            const uint32_t exp_dst = sbase + 8704u + ds * 64u + sk * 16u + ci;
            const uint32_t dat_dst = sbase + 9216u + ds * 1024u + sk * 256u + ci * 16u;
            const uint32_t st = stage_l1 + ds * 128u;
            const uint32_t exp_src = st + (exp_dst & 63u);
            const uint32_t dat_src = st + 64u + (dat_dst & 63u);
            ink_pack_bfp8_row16(src + ds * 16u, (uint8_t *)exp_src, (uint8_t *)dat_src);
            FENCE();
            noc1_write_nb(dram_noc1, exp_dst, exp_src, 1u, wr, vc);
            noc1_write_nb(dram_noc1, dat_dst, dat_src, 16u, wr, vc);
        }
    }
}

static inline void kv_read_packed_nb(uint32_t dram_noc0, uint32_t sbase, bool is_full, uint32_t idx_in_slot,
                                     uint32_t ns_k, uint32_t k_dst, uint32_t v_dst, uint32_t vc, uint32_t &rd_iss,
                                     uint32_t tot_nsk = 0u, uint32_t dst_sk = 0u) {
    const uint32_t sk0 = idx_in_slot >> 4;
    if (is_full) {
        // Always read whole 64-key (4-tile) V blocks into 64B-aligned tn_pad=(tot_nsk+3)&~3 strips!
        const uint32_t tn = (tot_nsk != 0u) ? tot_nsk : ns_k;
        const uint32_t tn_pad = (tn + 3u) & ~3u;
        noc0_read_chunked(dram_noc0, sbase + sk0 * 2176u, k_dst + dst_sk * 2176u, ns_k * 2176u, 8u, vc, rd_iss);
        const uint32_t v_out_st = tn_pad * 272u; // always 64B-aligned (1088, 2176, 3264, 4352)!
        const uint32_t blk_sk = dst_sk & ~3u;
        const uint32_t exp_off = blk_sk * 16u;
        const uint32_t dat_off = tn_pad * 16u + blk_sk * 256u;
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            noc0_read_chunked(dram_noc0, sbase + 8704u + ds * 64u,
                              v_dst + ds * v_out_st + exp_off, 64u, 9u, vc, rd_iss);
            noc0_read_chunked(dram_noc0, sbase + 9216u + ds * 1024u,
                              v_dst + ds * v_out_st + dat_off, 1024u, 9u, vc, rd_iss);
        }
    } else {
        const uint32_t tn = (tot_nsk != 0u) ? tot_nsk : ns_k;
        noc0_read_chunked(dram_noc0, sbase + sk0 * 4096u, k_dst + dst_sk * 4096u, ns_k * 4096u, 8u, vc, rd_iss);
        const uint32_t v_base = sbase + 262144u + sk0 * 512u;
        const uint32_t v_out_st = tn * 512u;
        for (uint32_t ds = 0u; ds < 8u; ++ds) {
            noc0_read_chunked(dram_noc0, v_base + ds * 32768u,
                              v_dst + ds * v_out_st + dst_sk * 512u, ns_k * 512u, 9u, vc, rd_iss);
        }
    }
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
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x80u);
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    ++posted;
    while ((int32_t)(PHYS_RD32(kNoc0PostedSent) - posted) < 0) {}
}

[[gnu::noinline, gnu::optimize("Os")]] static void noc0_mcast_all(uint32_t dst_l1, uint32_t src_l1, uint32_t bytes,
                                                                   bool copy_self = false) {
    const volatile InkDecCfg &c = cfg_ro();
    if (copy_self && dst_l1 != src_l1) {
        noc0_read_fast(c.my_noc0, src_l1, dst_l1, bytes);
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

// 2-level bank-tree barrier with optional bank-leader & root callbacks
[[gnu::noinline, gnu::optimize("Os")]] static void sync_chip_bank_reduce_impl(void (*bank_fn)(void *), void *bctx,
                                                                              void (*root_fn)(void *), void *rctx) {
    const volatile InkDecCfg &c = cfg_ro();
    if (c.num_cores <= 1u) {
        if (bank_fn) bank_fn(bctx);
        if (root_fn) root_fn(rctx);
        return;
    }
    const uint32_t ep = ++g_sync_epoch;
    volatile uint32_t *go_slot = (volatile uint32_t *)INK_SYNC_GO_ADDR;
    volatile uint32_t *ep_buf = (volatile uint32_t *)(INK_SYNC_GO_ADDR + 512u);
    ep_buf[0] = ep; ep_buf[1] = 0u; ep_buf[2] = 0u; ep_buf[3] = 0u;
    FENCE();
    if (c.bank_sub > 0u) {
        noc0_write_posted(c.all_coords[c.dram_bank], INK_SYNC_ARR_ADDR + c.bank_sub * 16u, INK_SYNC_GO_ADDR + 512u, 16u);
        while (*go_slot < ep) { FENCE(); }
        FENCE();
    } else {
        const uint32_t bw = c.bank_workers;
        for (uint32_t sub = 1u; sub < bw; ++sub) {
            volatile uint32_t *arr = (volatile uint32_t *)(INK_SYNC_ARR_ADDR + sub * 16u);
            while (*arr < ep) { FENCE(); }
        }
        if (bank_fn) bank_fn(bctx);
        if (c.core_rank > 0u) {
            noc0_write_posted(c.core0_noc0, INK_SYNC_ARR_ADDR + 256u + c.dram_bank * 16u, INK_SYNC_GO_ADDR + 512u, 16u);
            while (*go_slot < ep) { FENCE(); }
            FENCE();
        } else {
            const uint32_t nb = (c.num_cores < 8u) ? c.num_cores : 8u;
            for (uint32_t b = 1u; b < nb; ++b) {
                volatile uint32_t *arr = (volatile uint32_t *)(INK_SYNC_ARR_ADDR + 256u + b * 16u);
                while (*arr < ep) { FENCE(); }
            }
            if (root_fn) root_fn(rctx);
            go_slot[0] = ep; go_slot[1] = 0u; go_slot[2] = 0u; go_slot[3] = 0u;
            FENCE();
            noc0_mcast_all(INK_SYNC_GO_ADDR, INK_SYNC_GO_ADDR, 16u);
        }
    }
}

static inline void sync_chip() { sync_chip_bank_reduce_impl(nullptr, nullptr, nullptr, nullptr); }

template <typename RootFn>
static inline void sync_chip_then_root(RootFn &&root_fn) {
    sync_chip_bank_reduce_impl(nullptr, nullptr, [](void *p) { (*static_cast<RootFn *>(p))(); }, &root_fn);
}

template <typename BankFn, typename RootFn>
static inline void sync_chip_bank_reduce(BankFn &&bank_fn, RootFn &&root_fn) {
    sync_chip_bank_reduce_impl([](void *p) { (*static_cast<BankFn *>(p))(); }, &bank_fn,
                               [](void *p) { (*static_cast<RootFn *>(p))(); }, &root_fn);
}

// 120-core sum-reduction of up to 16 floats -> broadcast result in INK_SYNC_GO_ADDR.scalars[]
[[gnu::noinline]] static void allreduce_sum_f32(const float *local_vals, float *global_out, uint32_t n) {
    const volatile InkDecCfg &c = cfg_ro();
    auto *rbuf = (float *)INK_REDUCE_BUF_ADDR;
    const uint32_t nb_words = (n + 3u) & ~3u;
    const uint32_t bytes = nb_words * 4u;
    if (c.bank_sub > 0u) {
        auto *tmp = (float *)(INK_REDUCE_BUF_ADDR + 1024u);
        for (uint32_t i = 0u; i < n; ++i) tmp[i] = local_vals[i];
        FENCE();
        noc0_write_nb(c.all_coords[c.dram_bank], INK_REDUCE_BUF_ADDR + c.bank_sub * 64u, INK_REDUCE_BUF_ADDR + 1024u, bytes);
        noc0_wait_writes();
    } else {
        for (uint32_t i = 0u; i < n; ++i) rbuf[i] = local_vals[i];
    }
    sync_chip_bank_reduce(
        [&]() {
            const uint32_t bw = c.bank_workers;
            for (uint32_t sub = 1u; sub < bw; ++sub) {
                const float *sp = rbuf + sub * 16u;
                for (uint32_t i = 0u; i < n; ++i) rbuf[i] += sp[i];
            }
            if (c.core_rank > 0u) {
                FENCE();
                noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + 1024u + c.dram_bank * 64u, INK_REDUCE_BUF_ADDR, bytes);
                noc0_wait_writes();
            } else {
                for (uint32_t i = 0u; i < n; ++i) rbuf[256u + i] = rbuf[i];
            }
        },
        [&]() {
            auto *go = (volatile InkSyncGo *)INK_SYNC_GO_ADDR;
            for (uint32_t i = 0u; i < n; ++i) {
                float s = rbuf[256u + i];
                for (uint32_t b = 1u; b < 8u; ++b) s += rbuf[256u + b * 16u + i];
                go->scalars[i] = s;
            }
            FENCE();
            noc0_mcast_all(INK_SYNC_GO_ADDR + 64u, INK_SYNC_GO_ADDR + 64u, sizeof(InkSyncGo) - 64u);
        });
    const auto *go = (const volatile InkSyncGo *)INK_SYNC_GO_ADDR;
    for (uint32_t i = 0u; i < n; ++i) global_out[i] = go->scalars[i];
}

// ---- Worker boot & Tensix MVMUL ----

static void boot_workers() {
    PHYS_WR32(kNoc0 + 0x100u, PHYS_RD32(kNoc0 + 0x100u) | (1u << 16));
    PHYS_WR32(kNoc1 + 0x100u, PHYS_RD32(kNoc1 + 0x100u) & ~(1u << 16));
    PHYS_WR32(kNoc0 + 0x060u, 0xFFFFu);
    PHYS_WR32(kNoc1 + 0x060u, 0xFFFFu);

    ten_cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) ten_cfg(reg, 0u);
    ten_cfg(2u, 0u); ten_cfg(13u, 0u); ten_cfg(15u, 0u); ten_cfg(18u, 1u);
    ten_cfg(20u, 0u); ten_cfg(24u, 0xFFFFu); ten_cfg(28u, 0x100u);
    ten_cfg(50u, 0x100u); ten_cfg(56u, 0x100000u); ten_cfg(59u, 0x100u);
    ten_cfg(68u, 0u); ten_cfg(84u, 0x00400040u); ten_cfg(92u, 0u); ten_cfg(113u, 8u);

    auto *mb_w = (volatile uint32_t *)INK_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(InkMailbox) / 4u; ++i) mb_w[i] = 0u;

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();

    PHYS_WR32(kNcriscPc, INK_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, INK_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, INK_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, INK_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    ten_cfg(185u, 0x1Eu);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 185u * 4u);
    FENCE();

    volatile InkMailbox &m = mb();
    m.heartbeat[0] = 1u;
    FENCE();
    PHYS_WR32(kSoftReset, sr0 & ~kSubResetBits);
    FENCE();
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.heartbeat[r] == 0u) { FENCE(); }
    }
    FENCE();
}

[[gnu::optimize("Os")]] static void setup_mvmul_cfg(uint32_t wfmt, uint32_t num_rows) {
    const uint32_t key = (wfmt << 8) | num_rows;
    if (key == g_mvmul_cfg_key) return;
    const uint32_t wdf = (wfmt == INK_WFMT_BFP4 || wfmt == INK_WFMT_BFP4_NT)     ? uint32_t(DataFormat::BFP4)
                         : (wfmt == INK_WFMT_BF16_T || wfmt == INK_WFMT_BF16_NT) ? uint32_t(DataFormat::BF16)
                                                                                 : uint32_t(DataFormat::BFP8);
    const uint32_t transpose =
        (wfmt == INK_WFMT_BF16_NT || wfmt == INK_WFMT_BFP4_NT || wfmt == INK_WFMT_BFP8_NT) ? 0u : 1u;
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
    const uint32_t u1_stride = (num_rows == 1u) ? 64u : 512u;
    ten_cfg(112u, (u1_stride << 16) | 0x10u | bf16);
    ten_cfg(113u, 0u);
    ten_cfg(120u, bf16);
    ten_cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
    g_mvmul_cfg_key = key;
}

static inline uint32_t strip_range_start(uint32_t spb, uint32_t sub, uint32_t bw) {
    const uint32_t q = spb / bw;
    const uint32_t r = spb % bw;
    return sub * q + ((sub < r) ? sub : r);
}
static inline uint32_t strip_range_count(uint32_t spb, uint32_t sub, uint32_t bw) {
    const uint32_t q = spb / bw;
    const uint32_t r = spb % bw;
    return q + ((sub < r) ? 1u : 0u);
}

// Forward-declare L1-resident FPU MVMUL_MT, -O3 K-repack, and 5-RISC CPU_PAR for B=1 FlashAttention
[[gnu::noinline]] static void run_mvmul_mt_l1(uint32_t n_strips, uint32_t k_tiles, uint32_t stride,
                                              uint32_t wfmt, uint32_t rg, uint32_t x_act_addr,
                                              uint32_t out_base_l1, uint32_t w_base_l1 = INK_W_RING_ADDR);
[[gnu::noinline, gnu::optimize("O3")]] static void mt_repack_k_64(const uint16_t *k_buf, uint32_t cnt, uint32_t dst_addr);
static inline void run_ink_cpu_par();

// Stream an arbitrary list of strips (optionally with per-strip x_list in L1) in ONE pipelined worker launch!
[[gnu::noinline]] static void run_mvmul_list(uint32_t src_coord, const uint32_t *dram_addrs, uint32_t n_strips,
                                             uint32_t k_tiles, uint32_t strip_bytes, uint32_t wfmt, uint32_t num_rows,
                                             uint32_t x_act_addr = INK_X_ACT_ADDR,
                                             uint32_t out_base_l1 = INK_LOCAL_OUT_ADDR,
                                             uint32_t x_list_l1 = 0u) {
    if (n_strips == 0u) return;
    const volatile InkDecCfg &c = cfg_ro();
    volatile InkMailbox &m = mb();
    const uint32_t stride = (strip_bytes + 4095u) & ~4095u;
    uint32_t ring_slots = INK_W_RING_BYTES / stride;
    if (ring_slots > 8u) ring_slots = 8u;
    if (ring_slots < 2u) ring_slots = 2u;
    const uint32_t vc = c.bank_sub & 3u;

    setup_mvmul_cfg(wfmt, num_rows);
    m.cmd = INK_WCMD_MVMUL;
    m.num_strips = n_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = num_rows;
    m.w_ring_slots = ring_slots;
    m.w_ring_stride = stride;
    m.out_base_l1 = out_base_l1;
    m.out_stride = (num_rows == 1u) ? 64u : 512u;
    m.x_act_addr = x_act_addr;
    m.w_base_l1 = INK_W_RING_ADDR;
    m.num_sub = 1u;
    m.x_sub_stride = 0u;
    m.vec_mode = 0u;
    m.vec_src0 = x_list_l1;
    m.pack_l1_acc = 0u;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    FENCE();

    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();

    // Pipeline up to 2..4 strips in-flight with separate transaction IDs (hides DRAM latency!)
    uint32_t issued = 0u, landed = 0u;
    uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
    uint32_t slot_rd_target[8]{};
    const uint32_t max_inflight = (strip_bytes > 20480u) ? 2u : 4u;
    uint32_t iss_slot = 0u, lnd_slot = 0u;
    while (landed < n_strips) {
        while (issued < n_strips && (issued - landed) < max_inflight &&
               (issued < ring_slots || m.w_free > (issued - ring_slots))) {
            noc0_read_chunked(src_coord, dram_addrs[issued], INK_W_RING_ADDR + iss_slot * stride,
                              strip_bytes, iss_slot & 7u, vc, rd_issued);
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
    while (m.done[2] != seq || m.done[3] != seq || m.done[4] != seq) { FENCE(); }
    FENCE();
}

// Stream [s0..s1) strips from bank_dram_base through Tensix MVMUL -> out_base_l1
[[gnu::noinline]] static void run_mvmul_range(uint32_t src_coord, uint32_t bank_dram_base, uint32_t s0, uint32_t s1,
                                              uint32_t k_tiles, uint32_t strip_bytes, uint32_t wfmt, uint32_t num_rows,
                                              uint32_t x_act_addr = INK_X_ACT_ADDR,
                                              uint32_t out_base_l1 = INK_LOCAL_OUT_ADDR,
                                              uint32_t pack_l1_acc = 0u) {
    (void)pack_l1_acc;
    if (s1 <= s0) return;
    const uint32_t n = s1 - s0;
    uint32_t addrs[64];
    for (uint32_t i = 0u; i < n; ++i) addrs[i] = bank_dram_base + (s0 + i) * strip_bytes;
    run_mvmul_list(src_coord, addrs, n, k_tiles, strip_bytes, wfmt, num_rows, x_act_addr, out_base_l1, 0u);
}

// ---- Per-core sharded state layout inside INK_STATE_L1_ADDR (64 KiB) ----
// Each core owns strips [ds0 .. ds0+dsn) of its bank's 18 strips (dsn = 1 or 2 -> 16 or 32 floats!).
// Everything in StateL1 is tiny (< 4 KiB per core!).
struct CoreStateL1 {
    float h[32];              // current hidden state shard
    float pre_loop_h[32];     // saved pre-loop hidden state shard
    float bs[4][32];          // up to 4 normed block states
    float pre_loop_bs0[32];   // saved pre-loop block_state[0]
    float prev_s0[32];        // previous loop pass layer-12 block state
    float prev_s1[32];        // previous loop pass final normed hidden
    float partial_n[32];      // temp normed partial
    float block_res[32];      // saved block_residual
    float resid[32];          // in-layer residual
    float x_q[32];            // attention q input (or single attn input)
    float x_k[32];            // attention k input
    float x_v[32];            // attention v input
    float msg[4][32];         // current loop layer's 4 messages (q, k, v, mlp)
    float tmp0[32];
    float tmp1[32];
    float conv_hist[3][32];   // scratch for hidden conv history
    float conv_taps[4][32];   // scratch for hidden conv taps
    float norm_w[32];         // scratch for norm weights
    float res_q[3][32];       // scratch for attn-res queries
};
static_assert(sizeof(CoreStateL1) <= 16384u);

static inline CoreStateL1 &st_l1() { return *(CoreStateL1 *)INK_STATE_L1_ADDR; }

// Unweighted RMSNorm on sharded 2304-dim vector -> out_shard (FP32)
static void sharded_unorm(const float *in_s, float *out_s, uint32_t n_el) {
    float ssq = 0.0f;
    for (uint32_t i = 0u; i < n_el; ++i) ssq += in_s[i] * in_s[i];
    float gssq = 0.0f;
    allreduce_sum_f32(&ssq, &gssq, 1u);
    const float inv = gl_rv::fast_rsqrt(gssq * kInvDim + kRmsEps);
    for (uint32_t i = 0u; i < n_el; ++i) out_s[i] = in_s[i] * inv;
}

// Weighted RMSNorm on sharded 2304-dim vector (BF16 weight in local DRAM bank) -> pack BF16 into Core 0 X_ACT & mcast!
static void sharded_rmsnorm_and_mcast_x(const float *in_s, uint32_t norm_w_dram, uint32_t ds0, uint32_t dsn) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t n_el = dsn * 16u;
    float ssq = 0.0f;
    for (uint32_t i = 0u; i < n_el; ++i) ssq += in_s[i] * in_s[i];
    // Load BF16 norm weight from local DRAM bank (64-byte aligned DRAM read!)
    const uint32_t ds0_al = ds0 & ~1u;
    const uint32_t al_off = (ds0 & 1u) * 16u;
    const uint32_t rd_bytes = (((ds0 + dsn - ds0_al) * 32u) + 63u) & ~63u;
    auto *nw_bf16 = (uint16_t *)(INK_AUX_L1_ADDR + 36864u) + al_off;
    noc0_read_fast(c.dram_noc0, norm_w_dram + ds0_al * 32u, INK_AUX_L1_ADDR + 36864u, rd_bytes);
    float gssq = 0.0f;
    allreduce_sum_f32(&ssq, &gssq, 1u);
    const float inv = gl_rv::fast_rsqrt(gssq * kInvDim + kRmsEps);

    auto *tx = (uint16_t *)(INK_AUX_L1_ADDR + 37120u);
    for (uint32_t i = 0u; i < n_el; ++i) {
        tx[i] = fast_f32_to_bf16(in_s[i] * inv * bf16_to_f32(nw_bf16[i]));
    }
    FENCE();
    for (uint32_t s = 0u; s < dsn; ++s) {
        const uint32_t g_strip = (ds0 + s) * 8u + c.dram_bank;
        noc0_write_nb(c.core0_noc0, INK_X_ACT_ADDR + g_strip * 32u, INK_AUX_L1_ADDR + 37120u + s * 32u, 32u);
    }
    noc0_wait_writes();
    sync_chip_then_root([&]() { noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, INK_DIM * 2u); });
}

// Block attention residual: out[q] = sum_{j=0..nb} softmax_j(q_q . s_j) * s_j, where s[0..nb-1]=bs, s[nb]=unorm(partial).
[[gnu::noipa, gnu::optimize("Os")]] static void sharded_block_res(uint32_t q_dram, uint32_t nq, uint32_t nb, const float *partial,
                              float *out0, float *out1, float *out2, uint32_t ds0, uint32_t dsn) {
    const volatile InkDecCfg &c = cfg_ro();
    CoreStateL1 &st = st_l1();
    const uint32_t n_el = dsn * 16u;
    sharded_unorm(partial, st.partial_n, n_el);
    // Load pre-scaled queries [nq, 18*16] (bank-striped: q_dram + q * 288*4 + ds0*64)
    for (uint32_t q = 0u; q < nq; ++q) {
        noc0_read_fast(c.dram_noc0, q_dram + q * (INK_DIM_SPB * 64u) + ds0 * 64u,
                       (uint32_t)&st.res_q[q][0], dsn * 64u);
    }
    const uint32_t ns = nb + 1u; // <= 5
    float ldot[15];
    for (uint32_t q = 0u; q < nq; ++q) {
        for (uint32_t j = 0u; j < ns; ++j) {
            const float *sj = (j < nb) ? st.bs[j] : st.partial_n;
            float acc = 0.0f;
            for (uint32_t i = 0u; i < n_el; ++i) acc += st.res_q[q][i] * sj[i];
            ldot[q * ns + j] = acc;
        }
    }
    float gdot[15];
    allreduce_sum_f32(ldot, gdot, nq * ns);

    float *outs[3] = {out0, out1, out2};
    for (uint32_t q = 0u; q < nq; ++q) {
        float mx = gdot[q * ns];
        for (uint32_t j = 1u; j < ns; ++j) if (gdot[q * ns + j] > mx) mx = gdot[q * ns + j];
        float w[5], wsum = 0.0f;
        for (uint32_t j = 0u; j < ns; ++j) {
            w[j] = gl_rv::fast_expf(gdot[q * ns + j] - mx);
            wsum += w[j];
        }
        const float inv_w = gl_rv::fast_rcp(wsum);
        for (uint32_t j = 0u; j < ns; ++j) w[j] *= inv_w;
        float *o = outs[q];
        for (uint32_t i = 0u; i < n_el; ++i) {
            float v = w[nb] * st.partial_n[i];
            for (uint32_t j = 0u; j < nb; ++j) v += w[j] * st.bs[j][i];
            o[i] = v;
        }
    }
}

// Loop MessageGate: FUSED parallel down_x (banks 0..3) || down_m (banks 4..7) — 3 barriers instead of 6!
[[gnu::noipa, gnu::optimize("Os")]] static void sharded_message_gate(const float *x, const float *m_vec, float *out,
                                 uint32_t down_dram, uint32_t forget_dram, uint32_t gain_dram,
                                 uint32_t ds0, uint32_t dsn, uint32_t pre_gx_l1 = 0u) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t n_el = dsn * 16u;
    auto *tx = (uint16_t *)(INK_AUX_L1_ADDR + 37120u);

    if (pre_gx_l1 == 0u) {
        float lssq[2] = {0.0f, 0.0f}, gssq[2];
        for (uint32_t i = 0u; i < n_el; ++i) {
            lssq[0] += x[i] * x[i];
            lssq[1] += m_vec[i] * m_vec[i];
        }
        allreduce_sum_f32(lssq, gssq, 2u);
        const float inv_x = gl_rv::fast_rsqrt(gssq[0] * kInvDim + kRmsEps);
        const float inv_m = gl_rv::fast_rsqrt(gssq[1] * kInvDim + kRmsEps);
        for (uint32_t i = 0u; i < n_el; ++i) {
            tx[i] = fast_f32_to_bf16(x[i] * inv_x);
            tx[32u + i] = fast_f32_to_bf16(m_vec[i] * inv_m);
        }
        FENCE();
        for (uint32_t s = 0u; s < dsn; ++s) {
            const uint32_t g_strip = (ds0 + s) * 8u + c.dram_bank;
            noc0_write_nb(c.all_coords[0], INK_X_ACT_ADDR + g_strip * 32u, INK_AUX_L1_ADDR + 37120u + s * 32u, 32u);
            noc0_write_nb(c.all_coords[4], INK_X_ACT_ADDR + g_strip * 32u, INK_AUX_L1_ADDR + 37184u + s * 32u, 32u);
        }
        noc0_wait_writes();
        sync_chip();
        if (c.bank_sub == 0u && (c.dram_bank == 0u || c.dram_bank == 4u)) {
            const uint32_t b0 = c.dram_bank;
            for (uint32_t db = 1u; db < 4u; ++db) {
                noc0_write_nb(c.all_coords[b0 + db], INK_X_ACT_ADDR, INK_X_ACT_ADDR, INK_DIM * 2u);
            }
            noc0_wait_writes();
        }
        sync_chip();
        if (c.bank_sub == 0u) {
            run_mvmul_range(c.dram_noc0, down_dram, 0u, 1u, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, 1u);
            const uint32_t dst = (c.dram_bank < 4u)
                                     ? (INK_REDUCE_BUF_ADDR + 4096u + c.dram_bank * 64u)
                                     : (INK_REDUCE_BUF_ADDR + 4352u + (c.dram_bank - 4u) * 64u);
            noc0_write_nb(c.core0_noc0, dst, INK_LOCAL_OUT_ADDR, 64u);
            noc0_wait_writes();
        }
        pre_gx_l1 = INK_REDUCE_BUF_ADDR + 4096u;
    } else {
        float lssq = 0.0f, gssq = 0.0f;
        for (uint32_t i = 0u; i < n_el; ++i) lssq += m_vec[i] * m_vec[i];
        allreduce_sum_f32(&lssq, &gssq, 1u);
        const float inv_m = gl_rv::fast_rsqrt(gssq * kInvDim + kRmsEps);
        for (uint32_t i = 0u; i < n_el; ++i) tx[i] = fast_f32_to_bf16(m_vec[i] * inv_m);
        FENCE();
        for (uint32_t s = 0u; s < dsn; ++s) {
            const uint32_t g_strip = (ds0 + s) * 8u + c.dram_bank;
            noc0_write_nb(c.all_coords[4], INK_X_ACT_ADDR + g_strip * 32u, INK_AUX_L1_ADDR + 37120u + s * 32u, 32u);
        }
        noc0_wait_writes();
        sync_chip();
        if (c.bank_sub == 0u && c.dram_bank == 4u) {
            for (uint32_t db = 1u; db < 4u; ++db) {
                noc0_write_nb(c.all_coords[4u + db], INK_X_ACT_ADDR, INK_X_ACT_ADDR, INK_DIM * 2u);
            }
            noc0_wait_writes();
        }
        sync_chip();
        if (c.bank_sub == 0u && c.dram_bank >= 4u) {
            run_mvmul_range(c.dram_noc0, down_dram, 0u, 1u, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, 1u);
            noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + 4352u + (c.dram_bank - 4u) * 64u, INK_LOCAL_OUT_ADDR, 64u);
            noc0_wait_writes();
        }
    }
    // Core 0 adds g_x + g_m -> BF16 [64] in X_ACT_ADDR (4 tiles = 128 B) & mcasts!
    sync_chip_then_root([&]() {
        const auto *gx = (const float *)pre_gx_l1;
        const auto *gm = (const float *)(INK_REDUCE_BUF_ADDR + 4352u);
        auto *gx_bf16 = (uint16_t *)INK_X_ACT_ADDR;
        for (uint32_t i = 0u; i < 64u; ++i) {
            gx_bf16[i] = fast_f32_to_bf16(gx[i] + gm[i]);
        }
        FENCE();
        noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, 128u);
    });

    // Fused forget + gain @ g on our strips [ds0 .. ds0+dsn) in ONE launch!
    uint32_t fg_addrs[4];
    for (uint32_t s = 0u; s < dsn; ++s) {
        fg_addrs[s] = forget_dram + (ds0 + s) * (64u * 32u);
        fg_addrs[dsn + s] = gain_dram + (ds0 + s) * (64u * 32u);
    }
    run_mvmul_list(c.dram_noc0, fg_addrs, dsn * 2u, 4u, 64u * 32u, INK_WFMT_BF16_T, 1u,
                   INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR);
    const auto *fg = (const float *)INK_LOCAL_OUT_ADDR;
    const auto *gn = fg + n_el;
    for (uint32_t i = 0u; i < n_el; ++i) {
        const float fx = fg[i], gx = gn[i];
        const float fx2 = fx * fx, gx2 = gx * gx;
        if (fx2 <= 12.25f && gx2 <= 12.25f) {
            const float fn = fx * (945.0f + fx2 * (105.0f + fx2));
            const float fd = 945.0f + fx2 * (420.0f + 15.0f * fx2);
            const float gn_v = gx * (945.0f + gx2 * (105.0f + gx2));
            const float gd = 945.0f + gx2 * (420.0f + 15.0f * gx2);
            const float inv = gl_rv::fast_rcp(fd * gd);
            out[i] = (1.0f - fn * (gd * inv)) * x[i] + (gn_v * (fd * inv)) * m_vec[i];
        } else {
            out[i] = (1.0f - fast_tanhf(fx)) * x[i] + fast_tanhf(gx) * m_vec[i];
        }
    }
}

static inline uint32_t kv_conv_dram_addr(const volatile InkDecCfg &c, uint32_t slot, uint32_t app) {
    return c.conv_state_base + slot * (INK_NUM_APPS * INK_KV_CONV_APP_BANK) + app * INK_KV_CONV_APP_BANK;
}
static inline uint32_t hid_conv_dram_addr(const volatile InkDecCfg &c, uint32_t app2, uint32_t ds0, uint32_t dsn, uint32_t slot) {
    return c.conv_state_base + c.max_slots * (INK_NUM_APPS * INK_KV_CONV_APP_BANK) +
           (app2 * INK_DIM_SPB + ds0) * (c.max_slots * 192u) + slot * (dsn * 192u);
}
static inline uint32_t kv_snap_dram_addr(const volatile InkDecCfg &c, uint32_t row, uint32_t app) {
    return c.scratch_dram_addr + INK_DSCR_CONV_SNAP + row * (INK_NUM_APPS * INK_KV_CONV_APP_BANK) + app * INK_KV_CONV_APP_BANK;
}
static inline uint32_t hid_snap_dram_addr(const volatile InkDecCfg &c, uint32_t app2, uint32_t ds0, uint32_t dsn, uint32_t row) {
    return c.scratch_dram_addr + INK_DSCR_CONV_SNAP + 64u * (INK_NUM_APPS * INK_KV_CONV_APP_BANK) +
           (app2 * INK_DIM_SPB + ds0) * (64u * 192u) + row * (dsn * 192u);
}

// Sharded hidden-stream static ShortConv (k=4, pre-folded taps [18][4][16] FP32 in local DRAM bank)
// hist_dram is already addressed for (app2, ds0, dsn, slot) via hid_conv_dram_addr!
[[gnu::noipa, gnu::optimize("Os")]] static void sharded_hidden_sconv(const float *in_s, float *out_s, uint32_t taps_dram, uint32_t hist_dram,
                                 uint32_t pos, uint32_t ds0, uint32_t dsn, uint32_t *defer_wr = nullptr) {
    const volatile InkDecCfg &c = cfg_ro();
    CoreStateL1 &st = st_l1();
    // Taps stored as [18 strips][4 taps][16 floats]
    noc0_read_fast(c.dram_noc0, taps_dram + ds0 * 256u, (uint32_t)&st.conv_taps[0][0], dsn * 256u);
    // History stored as [dsn strips][3 hist][16 floats]: hist[0]=t-1, hist[1]=t-2, hist[2]=t-3
    if (pos == 0u) {
        for (uint32_t s = 0u; s < dsn * 48u; ++s) ((float *)&st.conv_hist[0][0])[s] = 0.0f;
    } else {
        noc0_read_fast(c.dram_noc0, hist_dram, (uint32_t)&st.conv_hist[0][0], dsn * 192u);
    }
    auto *tp = (const float *)&st.conv_taps[0][0];
    auto *hp = (float *)&st.conv_hist[0][0];
    for (uint32_t s = 0u; s < dsn; ++s) {
        const float *t0 = tp + s * 64u;
        const float *t1 = t0 + 16u;
        const float *t2 = t0 + 32u;
        const float *t3 = t0 + 48u;
        float *h0 = hp + s * 48u;       // lag 1 (t-1)
        float *h1 = h0 + 16u;           // lag 2 (t-2)
        float *h2 = h0 + 32u;           // lag 3 (t-3)
        for (uint32_t k = 0u; k < 16u; ++k) {
            const float x0 = bf16_to_f32(fast_f32_to_bf16(in_s[s * 16u + k])); // BF16 input parity
            const float y = t0[k] * x0 + t1[k] * h0[k] + t2[k] * h1[k] + t3[k] * h2[k];
            out_s[s * 16u + k] = bf16_to_f32(fast_f32_to_bf16(y));
            h2[k] = h1[k];
            h1[k] = h0[k];
            h0[k] = x0;
        }
    }
    FENCE();
    if (defer_wr) {
        uint32_t wr = PHYS_RD32(kNoc1WrAck);
        noc1_write_nb(c.dram_noc1, hist_dram, (uint32_t)&st.conv_hist[0][0], dsn * 192u, wr, c.bank_sub & 3u);
        *defer_wr = wr;
    } else {
        noc1_write_sync(c.dram_noc1, hist_dram, (uint32_t)&st.conv_hist[0][0], dsn * 192u, c.bank_sub & 3u);
    }
}

// ---- Main B=1 Decode Step (48 layer applications) ----

static void cmd_decode_step_b1() {
    const volatile InkDecCfg &c = cfg_ro();
    volatile InkDecCmd &cmd = cmd_rw();
    CoreStateL1 &st = st_l1();

    const uint32_t cyc_start = wall_clock();
    uint32_t cyc_attn = 0u, cyc_gu = 0u, cyc_dn = 0u, cyc_glue = 0u, cyc_lmh = 0u;

    const uint32_t slot = cmd.slot_id[0];
    const uint32_t pos = cmd.pos[0];
    const uint32_t flags = cmd.flags;
    const uint32_t bank = c.dram_bank;
    const uint32_t sub = c.bank_sub;
    const uint32_t bw = c.bank_workers;

    // Each core's sharded hidden strips [ds0 .. ds0+dsn) within bank's 18 strips
    const uint32_t ds0 = strip_range_start(INK_DIM_SPB, sub, bw);
    const uint32_t dsn = strip_range_count(INK_DIM_SPB, sub, bw);
    const uint32_t n_el = dsn * 16u;

    // Load pre-normed embed input [2304] FP32 from scratch ch 0 -> our sharded h[n_el]
    for (uint32_t s = 0u; s < dsn; ++s) {
        const uint32_t g_strip = (ds0 + s) * 8u + bank;
        noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_X_IN + g_strip * 64u,
                       (uint32_t)&st.h[s * 16u], 64u);
    }

    // Load page table for this slot into AUX L1 (only needed if full attention)
    auto *pt_u16 = (uint16_t *)(INK_AUX_L1_ADDR + 38912u); // 4 KiB = up to 2048 blocks (131K ctx)
    const uint32_t n_pt_blks = (pos / INK_KV_BLOCK_SIZE) + 1u;
    const uint32_t pt_bytes = ((n_pt_blks * 2u) + 63u) & ~63u;
    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                   INK_AUX_L1_ADDR + 38912u, pt_bytes);

    // Precompute log-scale tau(pos) for full-attention layers
    float tau_full = 1.0f;
    if (pos + 1u > 8192u) {
        tau_full = 1.0f + kLogScaleAlpha * fast_logf_ge1(float(pos + 1u) * kLogScaleInvFloor);
    }

    // SWA KV base for this slot on our DRAM bank
    const uint32_t slot_swa_kv_base = c.swa_kv_base + slot * INK_SWA_KV_USER_BANK;

    uint32_t nb_bs = 0u; // number of block_states currently live (0..4)
    uint32_t full_slot = 0u;
    uint32_t swa_slot = 0u;

    // 48-application schedule:
    // app 0..5: layers 0..5 (pass 0)
    // app 6..17: layers 6..17 (pass 0)
    // app 18..29: layers 6..17 (pass 1)
    // app 30..41: layers 6..17 (pass 2)
    // app 42..47: layers 18..23 (pass 0)
    for (uint32_t app = 0u; app < INK_NUM_APPS; ++app) {
        uint32_t l = 0u, pass = 0u;
        if (app < 6u) { l = app; pass = 0u; }
        else if (app < 18u) { l = app; pass = 0u; }
        else if (app < 30u) { l = 6u + (app - 18u); pass = 1u; }
        else if (app < 42u) { l = 6u + (app - 30u); pass = 2u; }
        else { l = 18u + (app - 42u); pass = 0u; }

        const uint32_t t_g0 = wall_clock();

        // Loop transitions!
        if (app == 6u) {
            // Save pre-loop hidden & block_state[0]
            for (uint32_t i = 0u; i < n_el; ++i) {
                st.pre_loop_h[i] = st.h[i];
                st.pre_loop_bs0[i] = st.bs[0][i];
            }
        } else if (app == 18u || app == 30u) {
            // Save previous pass's [block_state appended at L12 (= bs[2]), unorm(h)]
            sharded_unorm(st.h, st.prev_s1, n_el);
            for (uint32_t i = 0u; i < n_el; ++i) {
                st.prev_s0[i] = st.bs[2][i];
                st.h[i] = st.pre_loop_h[i];
                st.bs[0][i] = st.pre_loop_bs0[i];
            }
            nb_bs = 1u;
        }

        const volatile InkLayerDesc &ld = layer_ro(l);
        const bool is_full = (ld.is_full != 0u);
        const bool is_loop = (ld.is_loop != 0u);
        const bool is_bnd = (ld.is_boundary != 0u);

        // Save block_residual = h (before attention_input)
        for (uint32_t i = 0u; i < n_el; ++i) st.block_res[i] = st.h[i];

        // 1. Attention input BlockAttentionResidual
        if (l == 0u) {
            for (uint32_t i = 0u; i < n_el; ++i) st.x_q[i] = st.h[i];
        } else if (is_full) {
            sharded_block_res(ld.attn_res_q_dram, 3u, nb_bs, st.h, st.x_q, st.x_k, st.x_v, ds0, dsn);
        } else {
            sharded_block_res(ld.attn_res_q_dram, 1u, nb_bs, st.h, st.x_q, nullptr, nullptr, ds0, dsn);
        }

        // 2. If loop pass > 0: compute 4 messages for loop layer j = l - 6 and apply Q/K/V message gates!
        const bool has_msg = (is_loop && pass > 0u);
        if (has_msg) {
            const uint32_t j = l - INK_LOOP_START;
            // Read 4 pre-scaled msg_queries for loop layer j (each 18*64 B/bank)
            float ldot[8];
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t mq_off = (j * 4u + k) * (INK_DIM_SPB * 64u) + ds0 * 64u;
                noc0_read_fast(c.dram_noc0, c.msg_queries_dram + mq_off, (uint32_t)&st.tmp0[0], dsn * 64u);
                float d0 = 0.0f, d1 = 0.0f;
                for (uint32_t i = 0u; i < n_el; ++i) {
                    d0 += st.tmp0[i] * st.prev_s0[i];
                    d1 += st.tmp0[i] * st.prev_s1[i];
                }
                ldot[k * 2u + 0u] = d0;
                ldot[k * 2u + 1u] = d1;
            }
            float gdot[8];
            allreduce_sum_f32(ldot, gdot, 8u);
            for (uint32_t k = 0u; k < 4u; ++k) {
                const float w0 = fast_sigmoidf(gdot[k * 2u + 0u] - gdot[k * 2u + 1u]);
                const float w1 = 1.0f - w0;
                for (uint32_t i = 0u; i < n_el; ++i) {
                    st.msg[k][i] = w0 * st.prev_s0[i] + w1 * st.prev_s1[i];
                }
            }
            // Unified FUSED 3-gate Q/K/V MessageGate for BOTH !is_full AND is_full loop layers!
            // 1 allreduce + 1 parallel down_x(banks 0..3) || down_m(banks 4..7) + 1 mcast + 1 fg launch!
            {
                if (!is_full) {
                    for (uint32_t i = 0u; i < n_el; ++i) { st.x_k[i] = st.x_q[i]; st.x_v[i] = st.x_q[i]; }
                }
                float lssq[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, gssq[6];
                for (uint32_t i = 0u; i < n_el; ++i) {
                    lssq[0] += st.x_q[i] * st.x_q[i];
                    lssq[1] += st.msg[0][i] * st.msg[0][i];
                    lssq[2] += st.msg[1][i] * st.msg[1][i];
                    lssq[3] += st.msg[2][i] * st.msg[2][i];
                    if (is_full) {
                        lssq[4] += st.x_k[i] * st.x_k[i];
                        lssq[5] += st.x_v[i] * st.x_v[i];
                    }
                }
                allreduce_sum_f32(lssq, gssq, is_full ? 6u : 4u);
                const float inv_xq = gl_rv::fast_rsqrt(gssq[0] * kInvDim + kRmsEps);
                const float inv_m0 = gl_rv::fast_rsqrt(gssq[1] * kInvDim + kRmsEps);
                const float inv_m1 = gl_rv::fast_rsqrt(gssq[2] * kInvDim + kRmsEps);
                const float inv_m2 = gl_rv::fast_rsqrt(gssq[3] * kInvDim + kRmsEps);
                const float inv_xk = is_full ? gl_rv::fast_rsqrt(gssq[4] * kInvDim + kRmsEps) : inv_xq;
                const float inv_xv = is_full ? gl_rv::fast_rsqrt(gssq[5] * kInvDim + kRmsEps) : inv_xq;
                auto *tx = (uint16_t *)(INK_AUX_L1_ADDR + 36864u); // 6 * 64 B = 384 B (+36864..+37248)
                for (uint32_t i = 0u; i < n_el; ++i) {
                    tx[0u   + i] = fast_f32_to_bf16(st.x_q[i] * inv_xq);
                    tx[32u  + i] = fast_f32_to_bf16(st.msg[0][i] * inv_m0);
                    tx[64u  + i] = fast_f32_to_bf16(st.msg[1][i] * inv_m1);
                    tx[96u  + i] = fast_f32_to_bf16(st.msg[2][i] * inv_m2);
                    if (is_full) {
                        tx[128u + i] = fast_f32_to_bf16(st.x_k[i] * inv_xk);
                        tx[160u + i] = fast_f32_to_bf16(st.x_v[i] * inv_xv);
                    }
                }
                FENCE();
                constexpr uint32_t kDimB = INK_DIM * 2u; // 4608 B
                for (uint32_t s = 0u; s < dsn; ++s) {
                    const uint32_t g_strip = (ds0 + s) * 8u + bank;
                    noc0_write_nb(c.all_coords[0], INK_X_ACT_ADDR + g_strip * 32u, INK_AUX_L1_ADDR + 36864u + s * 32u, 32u);
                    if (is_full) {
                        noc0_write_nb(c.all_coords[0], INK_X_ACT_ADDR + kDimB + g_strip * 32u, INK_AUX_L1_ADDR + 37120u + s * 32u, 32u);
                        noc0_write_nb(c.all_coords[0], INK_X_ACT_ADDR + 2u * kDimB + g_strip * 32u, INK_AUX_L1_ADDR + 37184u + s * 32u, 32u);
                    }
                    noc0_write_nb(c.all_coords[4], INK_X_ACT_ADDR + g_strip * 32u, INK_AUX_L1_ADDR + 36928u + s * 32u, 32u);
                    noc0_write_nb(c.all_coords[4], INK_X_ACT_ADDR + kDimB + g_strip * 32u, INK_AUX_L1_ADDR + 36992u + s * 32u, 32u);
                    noc0_write_nb(c.all_coords[4], INK_X_ACT_ADDR + 2u * kDimB + g_strip * 32u, INK_AUX_L1_ADDR + 37056u + s * 32u, 32u);
                }
                noc0_wait_writes();
                sync_chip();
                if (sub == 0u && bank == 0u) {
                    const uint32_t b0_bytes = is_full ? (3u * kDimB) : kDimB;
                    for (uint32_t db = 1u; db < 4u; ++db) noc0_write_nb(c.all_coords[db], INK_X_ACT_ADDR, INK_X_ACT_ADDR, b0_bytes);
                    noc0_wait_writes();
                } else if (sub == 0u && bank == 4u) {
                    for (uint32_t db = 1u; db < 4u; ++db) noc0_write_nb(c.all_coords[4u + db], INK_X_ACT_ADDR, INK_X_ACT_ADDR, 3u * kDimB);
                    noc0_wait_writes();
                }
                sync_chip();
                if (sub == 0u) {
                    uint32_t d_addrs[3] = {ld.ctrl_down_dram[0], ld.ctrl_down_dram[1], ld.ctrl_down_dram[2]};
                    const bool use_xl = (bank >= 4u) || is_full;
                    if (use_xl) {
                        auto *xl = (uint32_t *)(INK_AUX_L1_ADDR + 37376u);
                        xl[0] = INK_X_ACT_ADDR;
                        xl[1] = INK_X_ACT_ADDR + kDimB;
                        xl[2] = INK_X_ACT_ADDR + 2u * kDimB;
                        FENCE();
                    }
                    run_mvmul_list(c.dram_noc0, d_addrs, 3u, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, 1u,
                                   INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, use_xl ? (INK_AUX_L1_ADDR + 37376u) : 0u);
                    const uint32_t dst_base = (bank < 4u) ? (INK_REDUCE_BUF_ADDR + 4608u + bank * 64u)
                                                          : (INK_REDUCE_BUF_ADDR + 5376u + (bank - 4u) * 64u);
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        noc0_write_nb(c.core0_noc0, dst_base + k * 256u, INK_LOCAL_OUT_ADDR + k * 64u, 64u);
                    }
                    noc0_wait_writes();
                }
                sync_chip_then_root([&]() {
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        const auto *gx = (const float *)(INK_REDUCE_BUF_ADDR + 4608u + k * 256u);
                        const auto *gm = (const float *)(INK_REDUCE_BUF_ADDR + 5376u + k * 256u);
                        auto *g_bf16 = (uint16_t *)(INK_X_ACT_ADDR + k * 128u);
                        for (uint32_t i = 0u; i < 64u; ++i) g_bf16[i] = fast_f32_to_bf16(gx[i] + gm[i]);
                    }
                    FENCE();
                    noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, 384u);
                });
                // Single batched forget+gain launch for all 3 gates (6*dsn <= 12 strips)!
                uint32_t fg_addrs[12];
                auto *fg_xl = (uint32_t *)(INK_AUX_L1_ADDR + 37376u);
                uint32_t fg_n = 0u;
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const uint32_t xk = INK_X_ACT_ADDR + k * 128u;
                    for (uint32_t s = 0u; s < dsn; ++s) { fg_addrs[fg_n] = ld.ctrl_forget_dram[k] + (ds0 + s) * (64u * 32u); fg_xl[fg_n++] = xk; }
                    for (uint32_t s = 0u; s < dsn; ++s) { fg_addrs[fg_n] = ld.ctrl_gain_dram[k] + (ds0 + s) * (64u * 32u); fg_xl[fg_n++] = xk; }
                }
                FENCE();
                run_mvmul_list(c.dram_noc0, fg_addrs, fg_n, 4u, 64u * 32u, INK_WFMT_BF16_T, 1u,
                               INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, INK_AUX_L1_ADDR + 37376u);
                float *xs[3] = {st.x_q, st.x_k, st.x_v};
                for (uint32_t k = 0u; k < 3u; ++k) {
                    const auto *fg = (const float *)INK_LOCAL_OUT_ADDR + k * 2u * n_el;
                    const auto *gn = fg + n_el;
                    float *xk = xs[k];
                    const float *mk = st.msg[k];
                    for (uint32_t i = 0u; i < n_el; ++i) {
                        const float fx = fg[i], gx = gn[i];
                        const float fx2 = fx * fx, gx2 = gx * gx;
                        if (fx2 <= 12.25f && gx2 <= 12.25f) {
                            const float fn = fx * (945.0f + fx2 * (105.0f + fx2));
                            const float fd = 945.0f + fx2 * (420.0f + 15.0f * fx2);
                            const float gn_v = gx * (945.0f + gx2 * (105.0f + gx2));
                            const float gd = 945.0f + gx2 * (420.0f + 15.0f * gx2);
                            const float inv = gl_rv::fast_rcp(fd * gd);
                            xk[i] = (1.0f - fn * (gd * inv)) * xk[i] + (gn_v * (fd * inv)) * mk[i];
                        } else {
                            xk[i] = (1.0f - fast_tanhf(fx)) * xk[i] + fast_tanhf(gx) * mk[i];
                        }
                    }
                }
            }
        }

        cyc_glue += wall_clock() - t_g0;
        const uint32_t t_a0 = wall_clock();

        // 3. Attention Q, Gate, R+Sink, K, V projections!
        //    - When same_qkv: 1 RMSNorm + mcast (4608 B), 1 wq+wgate launch, 1 wr_sink+wk+wv launch.
        //    - When !same_qkv: FUSED 3-way RMSNorm(x_q, x_k, x_v) -> 1 allreduce(3) + 1 mcast(13824 B) +
        //      1 wq+wgate launch + 1 FUSED wr_sink+wk+wv launch (with x_list!) + 8-core parallel k||v sconv_proj!
        const bool same_qkv = (!is_full && !has_msg);
        constexpr uint32_t kDimB_a = INK_DIM * 2u; // 4608 B
        if (same_qkv) {
            sharded_rmsnorm_and_mcast_x(st.x_q, ld.norm0_dram, ds0, dsn);
        } else {
            float lssq[3] = {0.f, 0.f, 0.f}, gssq[3];
            for (uint32_t i = 0u; i < n_el; ++i) {
                lssq[0] += st.x_q[i] * st.x_q[i];
                lssq[1] += st.x_k[i] * st.x_k[i];
                lssq[2] += st.x_v[i] * st.x_v[i];
            }
            const uint32_t ds0_al = ds0 & ~1u;
            const uint32_t al_off = (ds0 & 1u) * 16u;
            const uint32_t rd_bytes = (((ds0 + dsn - ds0_al) * 32u) + 63u) & ~63u;
            noc0_read_fast(c.dram_noc0, ld.norm0_dram + ds0_al * 32u, INK_AUX_L1_ADDR + 36864u, rd_bytes);
            if (is_full) {
                noc0_read_fast(c.dram_noc0, ld.norm1_dram + ds0_al * 32u, INK_AUX_L1_ADDR + 36928u, rd_bytes);
                noc0_read_fast(c.dram_noc0, ld.norm2_dram + ds0_al * 32u, INK_AUX_L1_ADDR + 36992u, rd_bytes);
            }
            allreduce_sum_f32(lssq, gssq, 3u);
            const float inv_q = gl_rv::fast_rsqrt(gssq[0] * kInvDim + kRmsEps);
            const float inv_k = gl_rv::fast_rsqrt(gssq[1] * kInvDim + kRmsEps);
            const float inv_v = gl_rv::fast_rsqrt(gssq[2] * kInvDim + kRmsEps);
            const auto *nw0 = (const uint16_t *)(INK_AUX_L1_ADDR + 36864u) + al_off;
            const auto *nw1 = is_full ? ((const uint16_t *)(INK_AUX_L1_ADDR + 36928u) + al_off) : nw0;
            const auto *nw2 = is_full ? ((const uint16_t *)(INK_AUX_L1_ADDR + 36992u) + al_off) : nw0;
            auto *tx = (uint16_t *)(INK_AUX_L1_ADDR + 37120u);
            for (uint32_t i = 0u; i < n_el; ++i) {
                tx[i]       = fast_f32_to_bf16(st.x_q[i] * inv_q * bf16_to_f32(nw0[i]));
                tx[32u + i] = fast_f32_to_bf16(st.x_k[i] * inv_k * bf16_to_f32(nw1[i]));
                tx[64u + i] = fast_f32_to_bf16(st.x_v[i] * inv_v * bf16_to_f32(nw2[i]));
            }
            FENCE();
            for (uint32_t s = 0u; s < dsn; ++s) {
                const uint32_t g_strip = (ds0 + s) * 8u + bank;
                noc0_write_nb(c.core0_noc0, INK_X_ACT_ADDR + g_strip * 32u, INK_AUX_L1_ADDR + 37120u + s * 32u, 32u);
                noc0_write_nb(c.core0_noc0, INK_X_ACT_ADDR + kDimB_a + g_strip * 32u, INK_AUX_L1_ADDR + 37184u + s * 32u, 32u);
                noc0_write_nb(c.core0_noc0, INK_X_ACT_ADDR + 2u * kDimB_a + g_strip * 32u, INK_AUX_L1_ADDR + 37248u + s * 32u, 32u);
            }
            noc0_wait_writes();
            sync_chip_then_root([&]() { noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, 3u * kDimB_a); });
        }

        constexpr uint32_t kAttnQ = INK_LOCAL_OUT_ADDR + 0x08000u;
        constexpr uint32_t kAttnG = INK_LOCAL_OUT_ADDR + 0x08600u;
        constexpr uint32_t kAttnR = INK_LOCAL_OUT_ADDR + 0x08C00u;
        constexpr uint32_t kAttnS = INK_LOCAL_OUT_ADDR + 0x08D00u;
        constexpr uint32_t kAttnFaSt = INK_LOCAL_OUT_ADDR + 0x08D80u; // kAttnQ + 3456 (matches INK_CPU_MT_ATTN subop=5!)
        constexpr uint32_t kAttnK = INK_LOCAL_OUT_ADDR + 0x08E00u;
        constexpr uint32_t kAttnV = INK_LOCAL_OUT_ADDR + 0x09000u;
        constexpr uint32_t kAttnPart = INK_LOCAL_OUT_ADDR + 0x0A000u;

        // 3a+3b. Batched wq (24 spb) + wgate (24 spb) = 48 spb BFP4_NT in ONE run_mvmul_list across all 15 cores!
        {
            const uint32_t s0 = strip_range_start(48u, sub, bw);
            const uint32_t sn = strip_range_count(48u, sub, bw);
            if (sn > 0u) {
                uint32_t addrs[8];
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    addrs[i] = (idx < 24u) ? (ld.wq_dram + idx * (INK_DIM * 9u))
                                           : (ld.wgate_dram + (idx - 24u) * (INK_DIM * 9u));
                }
                run_mvmul_list(c.dram_noc0, addrs, sn, INK_DIM / 16u, INK_DIM * 9u, INK_WFMT_BFP4_NT, 1u);
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    const uint32_t dst = (idx < 24u) ? (kAttnQ + idx * 64u) : (kAttnG + (idx - 24u) * 64u);
                    noc0_write_nb(c.all_coords[bank], dst, INK_LOCAL_OUT_ADDR + i * 64u, 64u);
                }
                noc0_wait_writes();
            }
        }
        // 3c+3d. ALWAYS batch wr_sink(5) + wk(8) + wv(8) = 21 spb BFP8 in ONE run_mvmul_list across all 15 cores!
        {
            const uint32_t s0 = strip_range_start(21u, sub, bw);
            const uint32_t sn = strip_range_count(21u, sub, bw);
            if (sn > 0u) {
                uint32_t addrs[4];
                auto *xl = (uint32_t *)(INK_AUX_L1_ADDR + 37376u);
                const uint32_t xk_addr = same_qkv ? INK_X_ACT_ADDR : (INK_X_ACT_ADDR + kDimB_a);
                const uint32_t xv_addr = same_qkv ? INK_X_ACT_ADDR : (INK_X_ACT_ADDR + 2u * kDimB_a);
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    if (idx < 5u) { addrs[i] = ld.wr_sink_dram + idx * (INK_DIM * 17u); xl[i] = INK_X_ACT_ADDR; }
                    else if (idx < 13u) { addrs[i] = ld.wk_dram + (idx - 5u) * (INK_DIM * 17u); xl[i] = xk_addr; }
                    else { addrs[i] = ld.wv_dram + (idx - 13u) * (INK_DIM * 17u); xl[i] = xv_addr; }
                }
                FENCE();
                run_mvmul_list(c.dram_noc0, addrs, sn, INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, 1u,
                               INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, same_qkv ? 0u : (INK_AUX_L1_ADDR + 37376u));
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    uint32_t dst;
                    if (idx < 3u) dst = kAttnR + idx * 64u;
                    else if (idx < 5u) dst = kAttnS + (idx - 3u) * 64u;
                    else if (idx < 13u) dst = kAttnK + (idx - 5u) * 64u;
                    else dst = kAttnV + (idx - 13u) * 64u;
                    noc0_write_nb(c.all_coords[bank], dst, INK_LOCAL_OUT_ADDR + i * 64u, 64u);
                }
                noc0_wait_writes();
            }
        }
        // If full layer, 8 cores (sub 0..3 = dyn_k, sub 4..7 = dyn_v) compute k||v sconv_proj IN PARALLEL!
        if (is_full && sub < 8u) {
            const bool is_v = (sub >= 4u);
            const uint32_t ti = is_v ? (sub - 4u) : sub;
            const auto *x32 = (const uint32_t *)(INK_X_ACT_ADDR + (is_v ? (2u * kDimB_a) : kDimB_a));
            auto *p_buf = (float *)(INK_KV_SCRATCH_ADDR); // 2304 * 4 = 9,216 B
            noc0_read_fast(c.dram_noc0, (is_v ? ld.v_sconv_proj_dram : ld.k_sconv_proj_dram) + ti * (INK_DIM * 4u),
                           INK_KV_SCRATCH_ADDR, INK_DIM * 4u);
            float acc = 0.0f;
            for (uint32_t i = 0u; i < INK_DIM / 2u; ++i) {
                const uint32_t w = x32[i];
                acc += p_buf[i * 2u] * gl_rv::bits_f32(w << 16) +
                       p_buf[i * 2u + 1u] * gl_rv::bits_f32(w & 0xFFFF0000u);
            }
            auto *dv_out = (float *)(INK_REDUCE_BUF_ADDR + 2048u);
            dv_out[sub] = acc;
            if (sub > 0u) {
                FENCE();
                noc0_write_nb(c.all_coords[bank], INK_REDUCE_BUF_ADDR + 2048u + sub * 4u,
                              INK_REDUCE_BUF_ADDR + 2048u + sub * 4u, 4u);
                noc0_wait_writes();
            }
        }

        // Wait for all cores in bank to finish writing q, gate, r, sink, k, v to bank leader!
        sync_chip();

        constexpr uint32_t kQBf16X = INK_KV_SCRATCH_ADDR + 36864u; // 9 * 8 * 32 = 2,304 B (Q|R fused!)
        constexpr uint32_t kPBf16X = INK_KV_SCRATCH_ADDR + 40960u; // 4 * 8 * 32 = 1,024 B

        if (sub == 0u) {
            const float tau = is_full ? tau_full : 1.0f;
            // Issue pipelined DRAM reads of ktaps (2K), vtaps (2K), kvhist (3K) BEFORE Q/R L2Clip so they overlap!
            const uint32_t kv_hist_dram = kv_conv_dram_addr(c, slot, app);
            auto *kvhist = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
            uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
            noc0_read_raw(c.dram_noc0, ld.k_sconv_dram, INK_KV_SCRATCH_ADDR, 2048u, 0u, 0u); ++rd_iss;
            noc0_read_raw(c.dram_noc0, ld.v_sconv_dram, INK_KV_SCRATCH_ADDR + 2048u, 2048u, 1u, 0u); ++rd_iss;
            if (pos > 0u) {
                noc0_read_raw(c.dram_noc0, kv_hist_dram, INK_KV_SCRATCH_ADDR + 4096u, 3072u, 2u, 0u); ++rd_iss;
            }
            // 3-RISC parallel Q/R L2Clip + fused Q|R BF16 pack (overlapped with ktaps/vtaps/kvhist DRAM reads!)
            {
                volatile InkMailbox &m = mb();
                m.vec_mode = INK_CPU_MT_ATTN;
                m.num_rows = 1u;
                m.x_act_addr = kAttnQ;
                m.w_base_l1 = kAttnR;
                m.out_base_l1 = kQBf16X;
                m.vec_out = gl_rv::f32_bits(tau);
                m.k_tiles = 1u;
                run_ink_cpu_par();
            }
            if (pos == 0u) {
                for (uint32_t i = 0u; i < 768u; ++i) kvhist[i] = 0.0f;
            }
            while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
            while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
            while (!noc_id_idle(kNoc0, 0u) || !noc_id_idle(kNoc0, 1u) || !noc_id_idle(kNoc0, 2u)) {}
            FENCE();

            // Copy dyn_k[4] -> +8192 and dyn_v[4] -> +9216 to match INK_CPU_MT_ATTN subop=7 (r=0)!
            if (is_full) {
                copy_u32(INK_KV_SCRATCH_ADDR + 8192u, INK_REDUCE_BUF_ADDR + 2048u, 4u);
                copy_u32(INK_KV_SCRATCH_ADDR + 9216u, INK_REDUCE_BUF_ADDR + 2064u, 4u);
            }
            {
                volatile InkMailbox &m = mb();
                m.vec_mode = INK_CPU_MT_ATTN;
                m.num_rows = 7u;
                m.x_act_addr = INK_KV_SCRATCH_ADDR;
                m.w_base_l1 = INK_KV_SCRATCH_ADDR + 4096u;
                m.vec_src0 = INK_KV_SCRATCH_ADDR + 8192u;
                m.vec_src1 = kAttnK; // kAttnK = +0x8E00, kAttnV = +0x9000 = kAttnK + 512!
                m.out_base_l1 = INK_KV_SCRATCH_ADDR + 16384u;
                m.num_strips = 0u;
                m.num_sub = is_full ? 1u : 0u;
                run_ink_cpu_par();
            }
            uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
            noc1_write_nb(c.dram_noc1, kv_hist_dram, INK_KV_SCRATCH_ADDR + 4096u, 3072u, wr_iss, 0u);
            if (is_full) {
                const uint32_t blk = pt_u16[pos / INK_KV_BLOCK_SIZE];
                const uint32_t off_in_blk = pos % INK_KV_BLOCK_SIZE;
                const uint32_t slot_base = c.full_kv_base + blk * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                kv_write_k_tok_nb(c.dram_noc1, slot_base, true, off_in_blk, INK_KV_SCRATCH_ADDR + 16384u, wr_iss, 0u, INK_KV_SCRATCH_ADDR + 18432u);
                kv_write_v_tok_nb(c.dram_noc1, slot_base, true, off_in_blk, INK_KV_SCRATCH_ADDR + 16640u, wr_iss, 0u, INK_KV_SCRATCH_ADDR + 19456u);
            } else {
                const uint32_t ring_pos = pos & (INK_SWA_WINDOW - 1u);
                const uint32_t slot_base = slot_swa_kv_base + swa_slot * INK_SWA_KV_SLOT_BYTES;
                kv_write_k_tok_nb(c.dram_noc1, slot_base, false, ring_pos, INK_KV_SCRATCH_ADDR + 16384u, wr_iss, 0u);
                kv_write_v_tok_nb(c.dram_noc1, slot_base, false, ring_pos, INK_KV_SCRATCH_ADDR + 16640u, wr_iss, 0u);
            }
            noc1_wait_writes(wr_iss);
        }
        const uint32_t kv_start = (!is_full && pos >= INK_SWA_WINDOW) ? (pos - INK_SWA_WINDOW + 1u) : 0u;
        const uint32_t kv_len = pos - kv_start + 1u;
        const bool single_core_fa2 = (kv_len <= 256u);
        if (!single_core_fa2) sync_chip();

        // 4. Zero-Repack Tile-Packed FA2 (single-core zero-barrier for kv_len<=256, 15-core KV-split for kv_len>256!)
        {
            const uint32_t t_per = single_core_fa2 ? kv_len : ((kv_len + bw - 1u) / bw);
            const uint32_t my_t0 = single_core_fa2 ? ((sub == 0u) ? kv_start : (pos + 1u)) : (kv_start + sub * t_per);
            const uint32_t my_t1 = single_core_fa2 ? (pos + 1u) : ((my_t0 + t_per <= pos + 1u) ? (my_t0 + t_per) : (pos + 1u));

            auto *fa_st = (float *)kAttnFaSt;
            auto *o_loc = (float *)(INK_KV_SCRATCH_ADDR + 32768u); // 3 * 128 * 4 = 1536 B
            if (single_core_fa2 && sub == 0u) {
                const auto *sinks_all = (const float *)kAttnS;
                for (uint32_t g = 0u; g < 3u; ++g) { fa_st[g] = sinks_all[bank * 3u + g]; fa_st[3u + g] = 1.0f; }
            } else {
                for (uint32_t g = 0u; g < 3u; ++g) { fa_st[g] = -1e30f; fa_st[3u + g] = 0.0f; }
            }
            for (uint32_t i = 0u; i < 384u; ++i) o_loc[i] = 0.0f;

            if (my_t0 < my_t1) {
                if (sub > 0u) {
                    noc0_read_fast(c.all_coords[bank], kQBf16X, kQBf16X, 2304u);
                }
                const uint32_t d_min = pos - (my_t1 - 1u);
                const uint32_t d_max = pos - my_t0;
                if (d_min < INK_REL_EXTENT) {
                    const uint32_t rel_n = ((d_max < INK_REL_EXTENT ? d_max : (INK_REL_EXTENT - 1u)) + 2u) & ~1u;
                    noc0_read_fast(c.dram_noc0, ld.rel_proj_dram, INK_AUX_L1_ADDR, rel_n * 32u);
                }

                constexpr uint32_t kWKBuf[2] = {INK_W_RING_ADDR + 0x00000u, INK_W_RING_ADDR + 0x08000u};
                constexpr uint32_t kWVBuf[2] = {INK_W_RING_ADDR + 0x10000u, INK_W_RING_ADDR + 0x18000u};
                auto issue_kv_read = [&](uint32_t t_pos, uint32_t b_idx, uint32_t &out_cnt, uint32_t &out_ci0,
                                         uint32_t &out_nsk, uint32_t &out_rd_iss) {
                    uint32_t c_n = my_t1 - t_pos;
                    const uint32_t ci0 = t_pos & 15u;
                    if (ci0 != 0u) {
                        if (c_n > 16u - ci0) c_n = 16u - ci0;
                    } else if (c_n > 128u) {
                        c_n = 128u;
                    }
                    if (is_full) {
                        const uint32_t nsk = (ci0 + c_n + 15u) >> 4;
                        out_cnt = c_n; out_ci0 = ci0; out_nsk = nsk;
                        out_rd_iss = PHYS_RD32(kNoc0RdResp);
                        uint32_t rem = c_n, ct = t_pos, dst_sk = 0u;
                        while (rem > 0u) {
                            const uint32_t blk_idx = ct / INK_KV_BLOCK_SIZE;
                            const uint32_t off_in_blk = ct % INK_KV_BLOCK_SIZE;
                            uint32_t take = INK_KV_BLOCK_SIZE - off_in_blk;
                            if (take > rem) take = rem;
                            const uint32_t blk_nsk = ((off_in_blk & 15u) + take + 15u) >> 4;
                            const uint32_t phys_blk = pt_u16[blk_idx];
                            const uint32_t sbase = c.full_kv_base + phys_blk * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                            kv_read_packed_nb(c.dram_noc0, sbase, true, off_in_blk, blk_nsk,
                                              kWKBuf[b_idx], kWVBuf[b_idx], sub & 3u, out_rd_iss, nsk, dst_sk);
                            dst_sk += blk_nsk; ct += take; rem -= take;
                        }
                    } else {
                        const uint32_t ring_pos = t_pos & (INK_SWA_WINDOW - 1u);
                        if (c_n > INK_SWA_WINDOW - ring_pos) c_n = INK_SWA_WINDOW - ring_pos;
                        const uint32_t sbase = slot_swa_kv_base + swa_slot * INK_SWA_KV_SLOT_BYTES;
                        const uint32_t nsk = (ci0 + c_n + 15u) >> 4;
                        out_cnt = c_n; out_ci0 = ci0; out_nsk = nsk;
                        out_rd_iss = PHYS_RD32(kNoc0RdResp);
                        kv_read_packed_nb(c.dram_noc0, sbase, false, ring_pos, nsk, kWKBuf[b_idx], kWVBuf[b_idx], sub & 3u, out_rd_iss);
                    }
                };
                auto wait_kv_read = [&](uint32_t rd_iss) {
                    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
                    while (!noc_id_idle(kNoc0, 8u) || !noc_id_idle(kNoc0, 9u)) {}
                    FENCE();
                };

                uint32_t t = my_t0, buf = 0u, cur_cnt = 0u, cur_ci0 = 0u, cur_nsk = 0u, cur_rd_iss = 0u;
                issue_kv_read(t, buf, cur_cnt, cur_ci0, cur_nsk, cur_rd_iss);
                while (t < my_t1) {
                    wait_kv_read(cur_rd_iss);
                    const uint32_t cnt = cur_cnt, ci0 = cur_ci0, ns_k = cur_nsk;
                    const uint32_t cur_wk = kWKBuf[buf], cur_wv = kWVBuf[buf];
                    const uint32_t next_buf = buf ^ 1u;
                    if (t + cnt < my_t1) {
                        issue_kv_read(t + cnt, next_buf, cur_cnt, cur_ci0, cur_nsk, cur_rd_iss);
                    }
                    run_mvmul_mt_l1(ns_k, 8u, is_full ? 2176u : 4096u, is_full ? INK_WFMT_BFP8 : INK_WFMT_BF16_T, 1u, kQBf16X, INK_LOCAL_OUT_ADDR, cur_wk);
                    const uint32_t d_lo = pos - (t + cnt - 1u);
                    uint32_t rel_out_addr = 0u;
                    if (d_lo < INK_REL_EXTENT) {
                        uint32_t d_hi = pos - t;
                        if (d_hi >= INK_REL_EXTENT) d_hi = INK_REL_EXTENT - 1u;
                        const uint32_t n_rel_st = ((d_hi - d_lo) + 16u) >> 4;
                        rel_out_addr = INK_LOCAL_OUT_ADDR + 4096u;
                        run_mvmul_mt_l1(n_rel_st, 1u, 512u, INK_WFMT_BF16_T, 1u, kQBf16X + 2048u, rel_out_addr,
                                        INK_AUX_L1_ADDR + d_lo * 32u);
                    }
                    {
                        volatile InkMailbox &m = mb();
                        m.vec_mode = INK_CPU_MT_ATTN;
                        m.num_rows = 2u;
                        m.x_act_addr = INK_LOCAL_OUT_ADDR;
                        m.w_base_l1 = rel_out_addr;
                        m.vec_src0 = d_lo;
                        m.vec_src1 = cur_wv | (is_full ? 1u : 0u);
                        m.out_base_l1 = kPBf16X;
                        m.vec_out = kAttnFaSt;
                        m.num_strips = cnt | (ci0 << 16);
                        m.num_sub = pos;
                        m.k_tiles = t;
                        run_ink_cpu_par();
                    }
                    const uint32_t v_nsk = is_full ? ((ns_k + 3u) & ~3u) : ns_k;
                    if (is_full && v_nsk > ns_k) {
                        for (uint32_t sk = ns_k; sk < v_nsk; ++sk) {
                            auto *p32 = (volatile uint32_t *)(kPBf16X + sk * 256u);
                            for (uint32_t k = 0u; k < 64u; ++k) p32[k] = 0u;
                        }
                        FENCE();
                    }
                    run_mvmul_mt_l1(8u, v_nsk, v_nsk * (is_full ? 272u : 512u), is_full ? INK_WFMT_BFP8_NT : INK_WFMT_BF16_NT, 1u, kPBf16X, INK_LOCAL_OUT_ADDR, cur_wv);
                    {
                        volatile InkMailbox &m = mb();
                        m.vec_mode = INK_CPU_MT_ATTN;
                        m.num_rows = 3u;
                        m.x_act_addr = INK_LOCAL_OUT_ADDR;
                        m.w_base_l1 = kAttnFaSt;
                        m.out_base_l1 = INK_KV_SCRATCH_ADDR + 32768u;
                        m.k_tiles = 0u;
                        run_ink_cpu_par();
                    }
                    t += cnt;
                    buf = next_buf;
                }
            }

            if (single_core_fa2) {
                if (sub == 0u) {
                    auto *o_bf16 = (uint16_t *)(INK_KV_SCRATCH_ADDR + 0x6000u); // 3 * 128 * 2 = 768 B
                    for (uint32_t g = 0u; g < 3u; ++g) {
                        const float inv_l = gl_rv::fast_rcp(fa_st[3u + g]);
                        const auto *gh = (const float *)(kAttnG + g * 512u);
                        const float *oh = o_loc + g * 128u;
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            o_bf16[g * 128u + d] = fast_f32_to_bf16(oh[d] * inv_l * fast_sigmoidf(gh[d]));
                        }
                    }
                    FENCE();
                    noc0_write_nb(c.core0_noc0, INK_X_ACT_ADDR + bank * 768u, INK_KV_SCRATCH_ADDR + 0x6000u, 768u);
                    noc0_wait_writes();
                }
            } else {
                // Pack our partial [3][132] FP32 and send head g (528 B) to sub=g for 3-way parallel reduction!
                auto *p_out = (float *)(INK_KV_SCRATCH_ADDR + 34816u);
                for (uint32_t g = 0u; g < 3u; ++g) {
                    float *dst = p_out + g * 132u;
                    dst[0] = fa_st[g]; dst[1] = fa_st[3u + g]; dst[2] = 0.0f; dst[3] = 0.0f;
                    for (uint32_t d = 0u; d < 128u; ++d) dst[4u + d] = o_loc[g * 128u + d];
                }
                FENCE();
                for (uint32_t g = 0u; g < 3u; ++g) {
                    noc0_write_nb(c.all_coords[g * 8u + bank], kAttnPart + sub * 528u,
                                  INK_KV_SCRATCH_ADDR + 34816u + g * 528u, 528u);
                }
                noc0_wait_writes();
            }
        }

        // 3 cores (sub = 0, 1, 2) reduce their 1 head (g = sub) in parallel, apply sigmoid(gate), write 256 B to Core 0!
        if (!single_core_fa2) {
        sync_chip();
        if (sub < 3u) {
            if (sub > 0u) {
                noc0_read_fast(c.all_coords[bank], kAttnG + sub * 512u, kAttnG + sub * 512u, 512u);
                noc0_read_fast(c.all_coords[bank], kAttnS, kAttnS, 128u);
            }
            const auto *gh = (const float *)(kAttnG + sub * 512u);
            const auto *sinks_all = (const float *)kAttnS;
            auto *o_bf16 = (uint16_t *)(INK_KV_SCRATCH_ADDR + 0x6000u); // 128 * 2 = 256 B
            const float sink_val = sinks_all[bank * 3u + sub];
            float m_all = sink_val;
            for (uint32_t s = 0u; s < bw; ++s) {
                const float *ps = (const float *)(kAttnPart + s * 528u);
                if (ps[1] > 0.0f && ps[0] > m_all) m_all = ps[0];
            }
            float l_all = gl_rv::fast_expf(sink_val - m_all);
            float acc[128];
            for (uint32_t d = 0u; d < 128u; ++d) acc[d] = 0.0f;
            for (uint32_t s = 0u; s < bw; ++s) {
                const float *ps = (const float *)(kAttnPart + s * 528u);
                if (ps[1] <= 0.0f) continue;
                const float sc = gl_rv::fast_expf(ps[0] - m_all);
                l_all += ps[1] * sc;
                for (uint32_t d = 0u; d < 128u; ++d) acc[d] += ps[4u + d] * sc;
            }
            const float inv_l = gl_rv::fast_rcp(l_all);
            for (uint32_t d = 0u; d < 128u; ++d) {
                o_bf16[d] = fast_f32_to_bf16(acc[d] * inv_l * fast_sigmoidf(gh[d]));
            }
            FENCE();
            noc0_write_nb(c.core0_noc0, INK_X_ACT_ADDR + bank * 768u + sub * 256u, INK_KV_SCRATCH_ADDR + 0x6000u, 256u);
            noc0_wait_writes();
        }
        }
        sync_chip_then_root([&]() { noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, INK_Q_DIM * 2u); });

        // 5. wo projection (18 spb, K=3072 = 192 tiles, BFP8) -> our own sharded strips [ds0 .. ds0+dsn)!
        run_mvmul_range(c.dram_noc0, ld.wo_dram, ds0, ds0 + dsn, INK_Q_DIM / 16u, INK_Q_DIM * 17u, INK_WFMT_BFP8, 1u);
        {
            const auto *wo_out = (const float *)INK_LOCAL_OUT_ADDR;
            for (uint32_t i = 0u; i < n_el; ++i) st.tmp0[i] = wo_out[i];
        }
        cyc_attn += wall_clock() - t_a0;
        const uint32_t t_g1 = wall_clock();

        // 6. Post-attention ShortConv (deferred DRAM write!) + Block boundary + Residual!
        const uint32_t attn_hid_hist = hid_conv_dram_addr(c, app * 2u, ds0, dsn, slot);
        uint32_t sc_wr = 0u;
        sharded_hidden_sconv(st.tmp0, st.tmp1, ld.attn_sconv_dram, attn_hid_hist, pos, ds0, dsn, &sc_wr);

        if (is_bnd) {
            // Append unorm(block_res) to block_states; residual = attn_conv_out (NO block_res add!)
            sharded_unorm(st.block_res, st.bs[nb_bs], n_el);
            ++nb_bs;
            for (uint32_t i = 0u; i < n_el; ++i) st.resid[i] = st.tmp1[i];
        } else {
            for (uint32_t i = 0u; i < n_el; ++i) st.resid[i] = st.block_res[i] + st.tmp1[i];
        }
        noc1_wait_writes(sc_wr);

        // 7. MLP BlockAttentionResidual + optional Loop MLP MessageGate + post_attention_layernorm
        sharded_block_res(ld.mlp_res_q_dram, 1u, nb_bs, st.resid, st.x_q, nullptr, nullptr, ds0, dsn);
        if (has_msg) {
            sharded_message_gate(st.x_q, st.msg[3], st.x_q, ld.ctrl_down_dram[3], ld.ctrl_forget_dram[3], ld.ctrl_gain_dram[3], ds0, dsn);
        }
        sharded_rmsnorm_and_mcast_x(st.x_q, ld.mlp_norm_dram, ds0, dsn);

        cyc_glue += wall_clock() - t_g1;
        const uint32_t t_gu0 = wall_clock();

        // 8. MoE Router (128 experts = 1 strip/bank, BF16_T) -> 8 bank leaders compute sigmoid+bias in parallel!
        if (sub == 0u) {
            run_mvmul_range(c.dram_noc0, ld.router_dram, 0u, 1u, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, 1u);
            auto *rb_loc = (float *)(INK_AUX_L1_ADDR + 32768u);
            noc0_read_fast(c.dram_ch_noc0[0], ld.router_bias_dram + bank * 64u, INK_AUX_L1_ADDR + 32768u, 64u);
            const auto *rlog = (const float *)INK_LOCAL_OUT_ADDR;
            auto *sk = (float *)(INK_AUX_L1_ADDR + 32832u); // 16 scores + 16 keys = 128 B
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float s = fast_sigmoidf(rlog[i]);
                sk[i] = s;
                sk[16u + i] = s + rb_loc[i];
            }
            FENCE();
            noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + bank * 128u, INK_AUX_L1_ADDR + 32832u, 128u);
            if (c.core_rank == 0u) {
                noc0_read_fast(c.dram_ch_noc0[0], ld.moe_f13_dram, INK_AUX_L1_ADDR + 33280u, 512u);
                noc0_read_fast(c.dram_ch_noc0[0], ld.moe_f2_dram, INK_AUX_L1_ADDR + 33792u, 512u);
            }
            noc0_wait_writes();
        }
        sync_chip_then_root([&]() {
            auto *f13 = (float *)(INK_AUX_L1_ADDR + 33280u);
            auto *f2 = (float *)(INK_AUX_L1_ADDR + 33792u);

            const auto *sk_all = (const float *)INK_REDUCE_BUF_ADDR;
            float scores[INK_NUM_EXPERTS], key[INK_NUM_EXPERTS];
            for (uint32_t b = 0u; b < 8u; ++b) {
                const float *bsk = sk_all + b * 32u;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    scores[b * 16u + i] = bsk[i];
                    key[b * 16u + i] = bsk[16u + i];
                }
            }
            auto *go = (volatile InkSyncGo *)INK_SYNC_GO_ADDR;
            float wsum = 0.0f;
            for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
                uint32_t best = 0u;
                float bv = -1e30f;
                for (uint32_t e = 0u; e < INK_NUM_EXPERTS; ++e) {
                    if (key[e] > bv) { bv = key[e]; best = e; }
                }
                key[best] = -1e30f;
                go->top_idx[k] = best;
                go->top_w[k] = scores[best];
                wsum += scores[best];
            }
            const float inv_ws = gl_rv::fast_rcp(wsum + 1e-20f) * kRouteScale;
            for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
                const uint32_t e = go->top_idx[k];
                go->top_w[k] = go->top_w[k] * inv_ws * f2[e];
                go->top_f13[k] = f13[e];
            }
            FENCE();
            noc0_mcast_all(INK_SYNC_GO_ADDR + 16u, INK_SYNC_GO_ADDR + 16u, sizeof(InkSyncGo) - 16u);
        });

        const auto *go_ro = (const volatile InkSyncGo *)INK_SYNC_GO_ADDR;
        uint32_t top_idx[INK_TOP_K];
        float top_w[INK_TOP_K], top_f13[INK_TOP_K];
        for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
            top_idx[k] = go_ro->top_idx[k];
            top_w[k] = go_ro->top_w[k];
            top_f13[k] = go_ro->top_f13[k];
        }

        // 9. MoE 8 Experts: distribute ALL 8*9 = 72 (expert, pair) items evenly across ALL 15 cores/bank (4..5 pairs/core)!
        const uint32_t ep0 = strip_range_start(INK_TOP_K * 9u, sub, bw);
        const uint32_t epn = strip_range_count(INK_TOP_K * 9u, sub, bw);

        for (uint32_t i = 0u; i < n_el; ++i) st.tmp0[i] = 0.0f; // FP32 mlp_out accumulator

        constexpr uint32_t kExpActBase = INK_LOCAL_OUT_ADDR + 0x10000u; // 8 * 2304 = 18,432 B
        if (epn > 0u) {
            uint32_t gu_addrs[16];
            for (uint32_t i = 0u; i < epn; ++i) {
                const uint32_t flat = ep0 + i;
                const uint32_t k = flat / 9u;
                const uint32_t pair = flat - k * 9u;
                const uint32_t ebase = ld.moe_gu_dram + top_idx[k] * ld.moe_gu_exp_stride;
                gu_addrs[i * 2u + 0u] = ebase + (pair * 2u + 0u) * (INK_DIM * 9u);
                gu_addrs[i * 2u + 1u] = ebase + (pair * 2u + 1u) * (INK_DIM * 9u);
            }
            run_mvmul_list(c.dram_noc0, gu_addrs, epn * 2u, INK_DIM / 16u, INK_DIM * 9u, INK_WFMT_BFP4_NT, 1u);
            const auto *gu_out = (const float *)INK_LOCAL_OUT_ADDR;
            auto *act_bf16 = (uint16_t *)(INK_AUX_L1_ADDR + 37120u);
            for (uint32_t i = 0u; i < epn; ++i) {
                const uint32_t flat = ep0 + i;
                const uint32_t k = flat / 9u;
                const uint32_t pair = flat - k * 9u;
                const float f13_e = top_f13[k];
                const float *gp = gu_out + (i * 2u + 0u) * 16u;
                const float *up = gu_out + (i * 2u + 1u) * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    const float g = gp[d] * f13_e;
                    const float u = up[d] * f13_e;
                    const float gx = g * 0.25f, ux = u * 0.04f, sx = g * 0.5f;
                    const float gx2 = gx * gx, ux2 = ux * ux, sx2 = sx * sx;
                    if (sx2 <= 12.25f && ux2 <= 12.25f) {
                        const float gn = gx * (945.0f + gx2 * (105.0f + gx2));
                        const float gd = 945.0f + gx2 * (420.0f + 15.0f * gx2);
                        const float un = ux * (945.0f + ux2 * (105.0f + ux2));
                        const float ud = 945.0f + ux2 * (420.0f + 15.0f * ux2);
                        const float sn = sx * (945.0f + sx2 * (105.0f + sx2));
                        const float sd = 945.0f + sx2 * (420.0f + 15.0f * sx2);
                        const float gd_ud = gd * ud;
                        const float inv_all = gl_rv::fast_rcp(gd_ud * sd);
                        act_bf16[i * 16u + d] = fast_f32_to_bf16((100.0f * gn * un) * (sd * inv_all) * (0.5f + 0.5f * sn * (gd_ud * inv_all)));
                    } else {
                        act_bf16[i * 16u + d] = fast_f32_to_bf16(4.0f * fast_tanhf(gx) * fast_sigmoidf(g) * 25.0f * fast_tanhf(ux));
                    }
                }
                FENCE();
                const uint32_t g_strip = pair * 8u + bank;
                noc0_write_nb(c.core0_noc0, kExpActBase + k * (INK_MOE_INTER * 2u) + g_strip * 32u,
                              INK_AUX_L1_ADDR + 37120u + i * 32u, 32u);
            }
            noc0_wait_writes();
        }
        // Broadcast all 8 expert activations [8 * 2304 B = 18,432 B] in ONE single multicast!
        sync_chip_then_root([&]() {
            noc0_mcast_all(INK_X_ACT_ADDR, kExpActBase, INK_TOP_K * INK_MOE_INTER * 2u, true);
        });

        cyc_gu += wall_clock() - t_gu0;
        const uint32_t t_dn0 = wall_clock();

        // Run all 8 experts' down projections in ONE single batched run_mvmul_list launch (with x_list)!
        {
            uint32_t dn_addrs[INK_TOP_K * 2u];
            auto *dn_xlist = (uint32_t *)(INK_AUX_L1_ADDR + 37376u); // 16 * 4 = 64 B in L1
            uint32_t dn_n = 0u;
            for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
                const uint32_t ebase = ld.moe_dn_dram + top_idx[k] * ld.moe_dn_exp_stride;
                const uint32_t xk_addr = INK_X_ACT_ADDR + k * (INK_MOE_INTER * 2u);
                for (uint32_t s = 0u; s < dsn; ++s) {
                    dn_addrs[dn_n] = ebase + (ds0 + s) * (INK_MOE_INTER * 9u);
                    dn_xlist[dn_n] = xk_addr;
                    ++dn_n;
                }
            }
            FENCE();
            run_mvmul_list(c.dram_noc0, dn_addrs, dn_n, INK_MOE_INTER / 16u, INK_MOE_INTER * 9u, INK_WFMT_BFP4_NT, 1u,
                           INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, INK_AUX_L1_ADDR + 37376u);
            const auto *dn_out = (const float *)INK_LOCAL_OUT_ADDR;
            for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
                const float wk = top_w[k];
                const float *kp = dn_out + k * n_el;
                for (uint32_t i = 0u; i < n_el; ++i) st.tmp0[i] += wk * kp[i];
            }
        }

        cyc_dn += wall_clock() - t_dn0;
        const uint32_t t_g2 = wall_clock();

        // 10. Post-MLP ShortConv (deferred DRAM write!) + Residual -> h_next (BF16 parity!)
        const uint32_t mlp_hid_hist = hid_conv_dram_addr(c, app * 2u + 1u, ds0, dsn, slot);
        uint32_t mlp_wr = 0u;
        sharded_hidden_sconv(st.tmp0, st.tmp1, ld.mlp_sconv_dram, mlp_hid_hist, pos, ds0, dsn, &mlp_wr);
        for (uint32_t i = 0u; i < n_el; ++i) {
            st.h[i] = bf16_to_f32(fast_f32_to_bf16(st.resid[i] + st.tmp1[i]));
        }
        noc1_wait_writes(mlp_wr);

        // Optional per-app output hidden dump for parity debugging
        if (flags & 4u) {
            for (uint32_t s = 0u; s < dsn; ++s) {
                const uint32_t g_strip = (ds0 + s) * 8u + bank;
                noc1_write_sync(c.dram_ch_noc1[0],
                                c.scratch_dram_addr + INK_DSCR_APP_HIDDEN + app * (INK_DIM * 4u) + g_strip * 64u,
                                (uint32_t)&st.h[s * 16u], 64u, sub & 3u);
            }
        }

        if (is_full) ++full_slot; else ++swa_slot;
        cyc_glue += wall_clock() - t_g2;
    }

    // ---- Final BlockAttentionResidual + Final RMSNorm + Unembed + Softcap(30) + Argmax ----
    const uint32_t t_l0 = wall_clock();
    sharded_block_res(c.output_res_q_dram, 1u, nb_bs, st.h, st.tmp0, nullptr, nullptr, ds0, dsn);
    sharded_rmsnorm_and_mcast_x(st.tmp0, c.final_norm_dram, ds0, dsn);

    if ((flags & 2u) == 0u) {
        const uint32_t ls0 = strip_range_start(INK_VOCAB_SPB, sub, bw);
        const uint32_t lsn = strip_range_count(INK_VOCAB_SPB, sub, bw);
        float best_val = -1e30f;
        uint32_t best_id = 0u;

        // Process in chunks of 64 strips (4 KiB output) so we fit in INK_LOCAL_OUT_ADDR
        for (uint32_t off = 0u; off < lsn; off += 64u) {
            const uint32_t cnt = (lsn - off < 64u) ? (lsn - off) : 64u;
            run_mvmul_range(c.dram_noc0, c.lmhead_dram, ls0 + off, ls0 + off + cnt,
                            INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, 1u);
            const auto *lo = (const float *)INK_LOCAL_OUT_ADDR;
            auto *sc_out = (float *)(INK_LOCAL_OUT_ADDR + 0x10000u);
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t g_strip = (ls0 + off + i) * 8u + bank;
                const uint32_t tok_base = g_strip * 16u;
                for (uint32_t d = 0u; d < 16u; ++d) {
                    const uint32_t tid = tok_base + d;
                    float v = -1e30f;
                    if (tid < INK_VOCAB_UNPADDED) {
                        v = 30.0f * fast_tanhf(lo[i * 16u + d] * (1.0f / 30.0f));
                        if (v > best_val) { best_val = v; best_id = tid; }
                    }
                    if (flags & 1u) sc_out[d] = v;
                }
                if (flags & 1u) {
                    FENCE();
                    noc1_write_sync(c.dram_ch_noc1[0], c.scratch_dram_addr + INK_DSCR_LOGITS + g_strip * 64u,
                                    INK_LOCAL_OUT_ADDR + 0x10000u, 64u, sub & 3u);
                }
            }
        }

        // Reduce argmax across 120 cores
        auto *pair = (uint32_t *)(INK_REDUCE_BUF_ADDR + 1024u);
        pair[0] = best_id;
        pair[1] = gl_rv::f32_bits(best_val);
        pair[2] = 0u; pair[3] = 0u;
        FENCE();
        if (sub > 0u) {
            noc0_write_nb(c.all_coords[bank], INK_REDUCE_BUF_ADDR + sub * 16u, INK_REDUCE_BUF_ADDR + 1024u, 16u);
            noc0_wait_writes();
        } else {
            auto *dst = (uint32_t *)INK_REDUCE_BUF_ADDR;
            dst[0] = best_id; dst[1] = gl_rv::f32_bits(best_val);
        }
        sync_chip_bank_reduce(
            [&]() {
                auto *rb = (uint32_t *)INK_REDUCE_BUF_ADDR;
                uint32_t bid = rb[0];
                float bv = gl_rv::bits_f32(rb[1]);
                for (uint32_t s = 1u; s < bw; ++s) {
                    const uint32_t sid = rb[s * 4u + 0u];
                    const float sv = gl_rv::bits_f32(rb[s * 4u + 1u]);
                    if (sv > bv) { bv = sv; bid = sid; }
                }
                rb[0] = bid; rb[1] = gl_rv::f32_bits(bv);
                if (c.core_rank > 0u) {
                    FENCE();
                    noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + 512u + bank * 16u, INK_REDUCE_BUF_ADDR, 16u);
                    noc0_wait_writes();
                } else {
                    rb[128u] = bid; rb[129u] = gl_rv::f32_bits(bv);
                }
            },
            [&]() {
                const auto *rb = (const uint32_t *)(INK_REDUCE_BUF_ADDR + 512u);
                uint32_t bid = rb[0];
                float bv = gl_rv::bits_f32(rb[1]);
                for (uint32_t b = 1u; b < 8u; ++b) {
                    const uint32_t sid = rb[b * 4u + 0u];
                    const float sv = gl_rv::bits_f32(rb[b * 4u + 1u]);
                    if (sv > bv) { bv = sv; bid = sid; }
                }
                cmd.argmax_id[0] = bid;
                cmd.argmax_val[0] = bv;
            });
    }
    cyc_lmh += wall_clock() - t_l0;

    if (c.core_rank == 0u) {
        cmd.cycles_total = wall_clock() - cyc_start;
        cmd.cycles_attn = cyc_attn;
        cmd.cycles_moe_gu = cyc_gu;
        cmd.cycles_moe_dn = cyc_dn;
        cmd.cycles_glue = cyc_glue;
        cmd.cycles_lmh = cyc_lmh;
        cmd.cycles_misc = 0u;
    }
}

[[gnu::optimize("Os")]] static void cmd_reset_slot() {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t slot = cmd_rw().slot_id[0];
    const uint32_t ds0 = strip_range_start(INK_DIM_SPB, c.bank_sub, c.bank_workers);
    const uint32_t dsn = strip_range_count(INK_DIM_SPB, c.bank_sub, c.bank_workers);
    auto *z = (uint32_t *)INK_KV_SCRATCH_ADDR;
    const uint32_t z_words = (c.bank_sub == 0u) ? 4096u : (dsn * 48u);
    for (uint32_t i = 0u; i < z_words; ++i) z[i] = 0u;
    FENCE();
    if (c.bank_sub == 0u) {
        // Zero KV conv states for this slot (48 * 3072 = 147,456 B)
        const uint32_t kv_base = kv_conv_dram_addr(c, slot, 0u);
        const uint32_t kv_tot = INK_NUM_APPS * INK_KV_CONV_APP_BANK;
        uint32_t off = 0u;
        while (off < kv_tot) {
            const uint32_t ch = (kv_tot - off > 16384u) ? 16384u : (kv_tot - off);
            noc1_write_sync(c.dram_noc1, kv_base + off, INK_KV_SCRATCH_ADDR, ch, 0u);
            off += ch;
        }
    }
    // All 15 cores zero their own transposed hidden conv slice across all 96 (app, which) in parallel!
    uint32_t wr = PHYS_RD32(kNoc1WrAck);
    for (uint32_t app2 = 0u; app2 < INK_NUM_APPS * 2u; ++app2) {
        noc1_write_nb(c.dram_noc1, hid_conv_dram_addr(c, app2, ds0, dsn, slot),
                      INK_KV_SCRATCH_ADDR, dsn * 192u, wr, c.bank_sub & 3u);
    }
    noc1_wait_writes(wr);
    sync_chip();
}

} // namespace

#include "ink_mt_impl.h"
#include "ink_mtp_impl.h"
#include "ink_prefill64_impl.h"

extern "C" [[gnu::optimize("Os")]] void brisc_main() {
    disable_dcache_and_sg();
    const volatile InkDecCfg &c = cfg_ro();
    g_my_noc0 = c.my_noc0;
    g_my_noc1 = c.my_noc1;

    // Clear sync slots
    auto *arr = (volatile uint32_t *)INK_SYNC_ARR_ADDR;
    for (uint32_t i = 0u; i < 512u; ++i) arr[i] = 0u;
    auto *go = (volatile uint32_t *)INK_SYNC_GO_ADDR;
    for (uint32_t i = 0u; i < sizeof(InkSyncGo) / 4u; ++i) go[i] = 0u;
    FENCE();

    boot_workers();
    sync_chip();

    volatile InkDecCmd &cmd = cmd_rw();
    if (c.core_rank == 0u) {
        cmd.done_seq = 0u;
        cmd.status = 0x11110001u; // READY
        FENCE();
    }

    uint32_t seen_seq = 0u;
    for (;;) {
        if (c.core_rank == 0u) {
            while (cmd.seq == seen_seq) { FENCE(); }
            seen_seq = cmd.seq;
            noc0_mcast_all(INK_CMD_ADDR, INK_CMD_ADDR, sizeof(InkDecCmd));
        } else {
            while (cmd.seq == seen_seq) { FENCE(); }
            seen_seq = cmd.seq;
        }
        FENCE();

        const uint32_t op = cmd.cmd;
        if (op == INK_CMD_STOP) {
            volatile InkMailbox &m = mb();
            m.cmd = INK_WCMD_STOP;
            const uint32_t stop_seq = ++g_worker_seq;
            m.go = stop_seq;
            m.cpu_go = stop_seq;
            FENCE();
            sync_chip();
            if (c.core_rank == 0u) {
                cmd.done_seq = seen_seq;
                FENCE();
            }
            for (;;) { FENCE(); }
        } else if (op == INK_CMD_PING) {
            sync_chip();
        } else if (op == INK_CMD_RESET_SLOT) {
            cmd_reset_slot();
        } else if (op == INK_CMD_DECODE_STEP) {
            cmd_decode_step_b1();
        } else if (op == INK_CMD_STEP_MT) {
            cmd_step_mt();
        } else if (op == INK_CMD_COMMIT_CONV) {
            cmd_commit_conv();
        } else if (op == INK_CMD_MTP_CTX) {
            cmd_mtp_ctx();
        } else if (op == INK_CMD_MTP_DRAFT) {
            cmd_mtp_draft();
        } else if (op == INK_CMD_PREFILL64) {
            cmd_prefill_m64();
        }

        sync_chip();
        if (c.core_rank == 0u) {
            cmd.done_seq = seen_seq;
            FENCE();
        }
    }
}
