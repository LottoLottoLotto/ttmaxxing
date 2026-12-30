// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-resident NCRISC worker for NemoChonk-Nano Stage 5B overlay_prefill (5-RISC MoE overlap).
// Runs strictly disjointly from BRISC:
//   - OP_Z_TRANSPOSE: streams raw BF16 z_lat[0..bs-1, 768] from L1 row ring -> kZTileL1 [q=0..11][g=0..rg-1]
//                     (overlapped with BRISC NOC0 z_lat reads + TRISC0/1/2 w2 of previous expert!)
//   - OP_Y_SCATTER:   gathers RNE BF16 y_tiled[g][s=0..47] -> 4-slot L1 staging -> NOC1 static-VC async writes
//                     (<= 3 in-flight, cmd_buf 2, IDs 10..13) to ExpOut DRAM (overlapped with TRISC0/1/2 w1!)
// Hard Law #1: NCRISC NEVER touches NOC0 and drains all NOC1 write acks before signaling mb.done.
#include <stdint.h>

#include "nc_pf_trisc.h"

#define PHYS_RD32(addr) (*(volatile uint32_t *)(addr))
#define PHYS_WR32(addr, data)                                                                                          \
    do {                                                                                                               \
        *(volatile uint32_t *)(addr) = (data);                                                                         \
    } while (0)
#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")

#define NOC_TARG_ADDR_LO 0x000u
#define NOC_TARG_ADDR_MID 0x004u
#define NOC_TARG_ADDR_HI 0x008u
#define NOC_RET_ADDR_LO 0x00Cu
#define NOC_RET_ADDR_MID 0x010u
#define NOC_RET_ADDR_HI 0x014u
#define NOC_PACKET_TAG 0x018u
#define NOC_CTRL 0x01Cu
#define NOC_AT_LEN_BE 0x020u
#define NOC_CMD_CTRL 0x040u
#define NOC_ID_LOGICAL 0x148u
#define NOC_CMD_BUF_OFFSET 0x800u

namespace {

constexpr uint32_t kNoc1 = 0xFFB30000u;
constexpr uint32_t kNoc1WrAck = kNoc1 + 0x204u;
constexpr uint32_t kNocOutIdBase = 0x240u;

static inline volatile NcPfNcriscMb &nc_mb() {
    return *(volatile NcPfNcriscMb *)NC_PF_NCRISC_MB_ADDR;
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

static inline bool noc1_id_idle(uint32_t id) {
    return (PHYS_RD32(kNoc1 + kNocOutIdBase + id * 4u) & 0xFFu) == 0u;
}

static inline void noc1_write_async(uint32_t self_coord, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1,
                                    uint32_t bytes, uint32_t id, uint32_t vc) {
    const uint32_t base = kNoc1 + 2u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL) != 0u) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, self_coord);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x02u | 0x10u | 0x80u | ((vc & 3u) << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
}

[[gnu::noinline]] static void run_z_transpose(volatile NcPfNcriscMb &m) {
    const uint32_t bs = m.bs;
    const uint32_t rg = m.rg;
    const uint32_t src_base = m.src_l1;
    const uint32_t dst_base = m.dst_l1;

    for (uint32_t j = 0u; j < bs; ++j) {
        while (m.z_ready <= j) {
            FENCE();
        }
        FENCE();
        const auto *src32 = (const uint32_t *)(src_base + j * 1536u);
        const uint32_t g = j >> 3;
        const uint32_t lr = j & 7u;
        for (uint32_t q = 0u; q < 12u; ++q) {
            auto *q_dst = (uint32_t *)(dst_base + (q * rg + g) * 1024u + lr * 32u);
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t *s = src32 + (q * 4u + sub) * 8u;
                uint32_t *d = q_dst + sub * 64u;
                d[0] = s[0];
                d[1] = s[1];
                d[2] = s[2];
                d[3] = s[3];
                d[4] = s[4];
                d[5] = s[5];
                d[6] = s[6];
                d[7] = s[7];
            }
        }
    }
    const uint32_t pad_end = rg * 8u;
    for (uint32_t j = bs; j < pad_end; ++j) {
        const uint32_t g = j >> 3;
        const uint32_t lr = j & 7u;
        for (uint32_t q = 0u; q < 12u; ++q) {
            auto *q_dst = (uint32_t *)(dst_base + (q * rg + g) * 1024u + lr * 32u);
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                uint32_t *d = q_dst + sub * 64u;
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
    FENCE();
}

[[gnu::noinline]] static void run_y_scatter(volatile NcPfNcriscMb &m, uint32_t self_coord) {
    const uint32_t bs = m.bs;
    const uint32_t y_tiled = m.src_l1;
    const uint32_t y_stage = m.dst_l1;
    const auto *items = (const uint32_t *)m.items_l1; // {uint16_t tok, uint16_t ks; float wt;}
    const uint32_t exp_out_dram = m.exp_out_dram;
    const uint32_t vc = m.vc & 3u;
    uint32_t dram_noc1[8];
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        dram_noc1[ch] = m.dram_noc1[ch];
    }

    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t slot_tgt[4] = {wr_issued, wr_issued, wr_issued, wr_issued};
    for (uint32_t j = 0u; j < bs; ++j) {
        const uint32_t sl = j & 3u;
        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[sl]) < 0 || !noc1_id_idle(10u + sl)) {
        }
        const uint32_t g = j >> 3;
        const uint32_t lr = j & 7u;
        const uint32_t y_dst = y_stage + sl * 1536u;
        for (uint32_t s = 0u; s < 48u; ++s) {
            const auto *s32 = (const uint32_t *)(y_tiled + (g * 48u + s) * 256u + lr * 32u);
            auto *d32 = (uint32_t *)(y_dst + s * 32u);
            d32[0] = s32[0];
            d32[1] = s32[1];
            d32[2] = s32[2];
            d32[3] = s32[3];
            d32[4] = s32[4];
            d32[5] = s32[5];
            d32[6] = s32[6];
            d32[7] = s32[7];
        }
        FENCE();
        // Hard Law #1: strictly <= 3 in-flight static-VC NOC1 DRAM writes!
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 3u) {
        }
        const uint32_t tk = items[j * 2u];
        const uint32_t tok = tk & 0xFFFFu;
        const uint32_t ks = (tk >> 16) & 0xFFu;
        const uint32_t dst_off = ((tok >> 3) * NC_TOP_K + ks) * 1536u;
        noc1_write_async(self_coord, dram_noc1[tok & 7u], exp_out_dram + dst_off, y_dst, 1536u, 10u + sl, vc);
        slot_tgt[sl] = ++wr_issued;
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_issued) < 0 || !noc1_id_idle(10u) || !noc1_id_idle(11u) ||
           !noc1_id_idle(12u) || !noc1_id_idle(13u)) {
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_z_transpose_mt(volatile NcPfNcriscMb &m) {
    const uint32_t bs = m.bs;
    const uint32_t rg = m.rg;
    const uint32_t src_base = m.src_l1;
    const uint32_t dst_base = m.dst_l1;

    // Face-contiguous [mb=0..1][k=0..47][r=0..63][16 BF16 = 32 B] for NC_PF_TRISC_MOE_GEMM_MT.
    // 8-word load-before-store blocking hides Blackhole RV32 uncached L1 load latency (~3.5x faster!).
    for (uint32_t j = 0u; j < bs; ++j) {
        while (m.z_ready <= j) {
            FENCE();
        }
        FENCE();
        const auto *__restrict__ src32 = (const uint32_t *)(src_base + j * 1536u);
        const uint32_t mb = j >> 6;
        const uint32_t r = j & 63u;
        const uint32_t row_base = dst_base + mb * (48u * 2048u) + r * 32u;
        for (uint32_t k = 0u; k < 48u; ++k) {
            const uint32_t *__restrict__ s = src32 + k * 8u;
            auto *__restrict__ d = (uint32_t *)(row_base + k * 2048u);
            uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
            uint32_t v4 = s[4], v5 = s[5], v6 = s[6], v7 = s[7];
            asm volatile("" : "+r"(v0), "+r"(v1), "+r"(v2), "+r"(v3), "+r"(v4), "+r"(v5), "+r"(v6), "+r"(v7));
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
    const uint32_t pad_end = rg * 8u;
    for (uint32_t j = bs; j < pad_end; ++j) {
        const uint32_t mb = j >> 6;
        const uint32_t r = j & 63u;
        const uint32_t row_base = dst_base + mb * (48u * 2048u) + r * 32u;
        for (uint32_t k = 0u; k < 48u; ++k) {
            auto *__restrict__ d = (uint32_t *)(row_base + k * 2048u);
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
    FENCE();
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_y_scatter_mt(volatile NcPfNcriscMb &m, uint32_t self_coord) {
    const uint32_t bs = m.bs;
    const uint32_t y_tiled = m.src_l1;
    const uint32_t y_stage = m.dst_l1;
    const auto *items = (const uint32_t *)m.items_l1; // {uint16_t tok, uint16_t ks; float wt;}
    const uint32_t exp_out_dram = m.exp_out_dram;
    uint32_t dram_noc1[8];
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        dram_noc1[ch] = m.dram_noc1[ch];
    }

    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t slot_tgt[4] = {wr_issued, wr_issued, wr_issued, wr_issued};
    for (uint32_t j = 0u; j < bs; ++j) {
        const uint32_t sl = j & 3u;
        while ((int32_t)(PHYS_RD32(kNoc1WrAck) - slot_tgt[sl]) < 0 || !noc1_id_idle(10u + sl)) {
        }
        const uint32_t mb = j >> 6;
        const uint32_t r = j & 63u;
        const uint32_t row_base = y_tiled + mb * (48u * 2048u) + r * 32u;
        const uint32_t y_dst = y_stage + sl * 1536u;
        for (uint32_t s = 0u; s < 48u; ++s) {
            const auto *__restrict__ s32 = (const uint32_t *)(row_base + s * 2048u);
            auto *__restrict__ d32 = (uint32_t *)(y_dst + s * 32u);
            uint32_t v0 = s32[0], v1 = s32[1], v2 = s32[2], v3 = s32[3];
            uint32_t v4 = s32[4], v5 = s32[5], v6 = s32[6], v7 = s32[7];
            asm volatile("" : "+r"(v0), "+r"(v1), "+r"(v2), "+r"(v3), "+r"(v4), "+r"(v5), "+r"(v6), "+r"(v7));
            d32[0] = v0;
            d32[1] = v1;
            d32[2] = v2;
            d32[3] = v3;
            d32[4] = v4;
            d32[5] = v5;
            d32[6] = v6;
            d32[7] = v7;
        }
        FENCE();
        // Hard Law #1: strictly <= 4 in-flight static-VC (ch & 3u) NOC1 DRAM writes across 3 endpoints/ch!
        while ((uint32_t)(wr_issued - PHYS_RD32(kNoc1WrAck)) >= 4u) {
        }
        const uint32_t tk = items[j * 2u];
        const uint32_t tok = tk & 0xFFFFu;
        const uint32_t ks = (tk >> 16) & 0xFFu;
        const uint32_t dst_off = ((tok >> 3) * NC_TOP_K + ks) * 1536u;
        const uint32_t ch = tok & 7u;
        noc1_write_async(self_coord, dram_noc1[ch], exp_out_dram + dst_off, y_dst, 1536u, 10u + sl, ch & 3u);
        slot_tgt[sl] = ++wr_issued;
    }
    while ((int32_t)(PHYS_RD32(kNoc1WrAck) - wr_issued) < 0 || !noc1_id_idle(10u) || !noc1_id_idle(11u) ||
           !noc1_id_idle(12u) || !noc1_id_idle(13u)) {
    }
    FENCE();
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_dsa_hist(volatile NcPfNcriscMb &m) {
    pf_dsa_p1_max_hist_slice((const uint32_t *)m.src_l1, m.dram_noc1[0], m.exp_out_dram, m.vc, m.bs, m.rg, m.dst_l1,
                             m.items_l1, m.dram_noc1[1], m._pad0, m.dram_noc1[2], m.dram_noc1[3]);
    FENCE();
}

[[gnu::noinline, gnu::optimize("O3")]] static void run_dsa_stream(volatile NcPfNcriscMb &m) {
    pf_dsa_p2_stream_slice((const uint32_t *)m.src_l1, (const uint32_t *)m.dst_l1, (const uint32_t *)m.dram_noc1[4],
                           m.dram_noc1[0], m.vc, m.bs, m.rg, m.items_l1, m.exp_out_dram, m.dram_noc1[2],
                           (PfDsaTopkQ *)m.dram_noc1[3], m._pad0);
    FENCE();
}

static inline void copy_u32_8w(uint32_t *__restrict__ d, const uint32_t *__restrict__ s, uint32_t n_words) {
    for (uint32_t i = 0u; i < n_words; i += 8u) {
        uint32_t v0 = s[i + 0u], v1 = s[i + 1u], v2 = s[i + 2u], v3 = s[i + 3u];
        uint32_t v4 = s[i + 4u], v5 = s[i + 5u], v6 = s[i + 6u], v7 = s[i + 7u];
        asm volatile("" : "+r"(v0), "+r"(v1), "+r"(v2), "+r"(v3), "+r"(v4), "+r"(v5), "+r"(v6), "+r"(v7));
        d[i + 0u] = v0;
        d[i + 1u] = v1;
        d[i + 2u] = v2;
        d[i + 3u] = v3;
        d[i + 4u] = v4;
        d[i + 5u] = v5;
        d[i + 6u] = v6;
        d[i + 7u] = v7;
    }
}

// OP 8: 50/50 BRISC+NCRISC parallel 8-word load-before-store GDP conv1d de-face + 3-tap carry!
// NCRISC copies 3-tap carry (directly from prev in_ring slot on wi>0, zero l_prev3 spill!) + de-faces [0..wt>>1),
// while BRISC simultaneously de-faces [wt>>1..wt) and releases d.w_ready to TRISC0.
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_deface(volatile NcPfNcriscMb &m) {
    const uint32_t n_win = m.bs;
    const uint32_t last_toks = m.rg;
    const uint32_t l_oblk = m.src_l1;
    const uint32_t l_in = m.dst_l1;
    const uint32_t l_prev3 = m.items_l1;

    for (uint32_t wi = 0u; wi < n_win; ++wi) {
        while (m.z_ready <= wi) {
            FENCE();
        }
        FENCE();
        const uint32_t wt = (wi + 1u < n_win) ? 64u : last_toks;
        const uint32_t k_mid = wt >> 1;
        const uint32_t slot_addr = l_in + (wi & 1u) * 0x2400u;
        const uint32_t carry_src = (wi == 0u) ? l_prev3 : (l_in + ((wi - 1u) & 1u) * 0x2400u + 64u * 128u);
        copy_u32_8w((uint32_t *)slot_addr, (const uint32_t *)carry_src, 96u);

        const auto *__restrict__ b32 = (const uint32_t *)(l_oblk + (wi & 1u) * 8192u);
        auto *__restrict__ dst32 = (uint32_t *)(slot_addr + 3u * 128u);
        for (uint32_t k = 0u; k < k_mid; ++k) {
            uint32_t *__restrict__ dk = dst32 + k * 32u;
            for (uint32_t f = 0u; f < 4u; ++f) {
                copy_u32_8w(dk + f * 8u, b32 + (f * 64u + k) * 8u, 8u);
            }
        }
        FENCE();
        m._pad0 = wi + 1u;
        FENCE();
    }
}

// OP 9: 8-word load-before-store GDP onrm re-face (l_y[nt,64] -> l_ablk[4,64,16] + tail zero-pad)!
[[gnu::noinline, gnu::optimize("O3")]] static void run_gdp_onrm_reface(volatile NcPfNcriscMb &m) {
    const uint32_t nt = m.bs;
    const auto *__restrict__ y32 = (const uint32_t *)m.src_l1;
    auto *__restrict__ a32 = (uint32_t *)m.dst_l1;

    for (uint32_t r = 0u; r < nt; ++r) {
        const uint32_t *__restrict__ sr = y32 + r * 32u;
        copy_u32_8w(a32 + (0u * 64u + r) * 8u, sr + 0u, 8u);
        copy_u32_8w(a32 + (1u * 64u + r) * 8u, sr + 8u, 8u);
        copy_u32_8w(a32 + (2u * 64u + r) * 8u, sr + 16u, 8u);
        copy_u32_8w(a32 + (3u * 64u + r) * 8u, sr + 24u, 8u);
    }
    if (nt < 64u) {
        for (uint32_t f = 0u; f < 4u; ++f) {
            for (uint32_t r = nt; r < 64u; ++r) {
                uint32_t *__restrict__ df = a32 + (f * 64u + r) * 8u;
                df[0] = 0u;
                df[1] = 0u;
                df[2] = 0u;
                df[3] = 0u;
                df[4] = 0u;
                df[5] = 0u;
                df[6] = 0u;
                df[7] = 0u;
            }
        }
    }
    FENCE();
}

// OP 10: 5-RISC Mode-1 exact Top-2048 radix slice (1-cycle LDM hist[1024])!
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_radix_m1(volatile NcPfNcriscMb &m) {
    pf_dsa_radix_m1_slice((const float *)m.src_l1, m.dram_noc1[0], m.dram_noc1[1], m.dram_noc1[2], m.bs, m.rg,
                          m.items_l1, (uint16_t *)m.dst_l1);
    FENCE();
}

// OP 11: 5-RISC Step-5 bit-exact SW RNE BFP8 KV+K_idx block packing!
[[gnu::noinline, gnu::optimize("Os")]] static void run_dsa_pack_s5(volatile NcPfNcriscMb &m) {
    const auto *tail = (const uint16_t *)m.src_l1;
    pf_dsa_pack_s5_range(tail, tail + 4096u, tail + 8192u, (uint8_t *)m.dst_l1, m.bs, m.rg);
    FENCE();
}

// OP 12: 5-RISC WY-GDP Phase-1 tile scatter:
//   vc == 0: V-tile scatter (l_vraw[3 hh][nt][64] -> l_vtiles[4 cb_v][3 rb][16][16] BF16)
//   vc == 1: K1-tile scatter (l_kraw[2..3][nt][64] -> l_qk[1..3][r][0..127] BF16 for hh=1)
[[gnu::noinline, gnu::optimize("Os")]] static void run_gdp_wy_vtile(volatile NcPfNcriscMb &m) {
    const uint32_t nt = m.bs;
    const uint32_t src_base = m.src_l1;
    const uint32_t dst_base = m.dst_l1;
    if (m.vc == 1u) {
        for (uint32_t t = 0u; t < nt; ++t) {
            const uint32_t s = t * 3u + 1u;
            const uint32_t dst_lo = dst_base + (1u + (s >> 4)) * 4096u + (s & 15u) * 128u;
            copy_u32_8w((uint32_t *)dst_lo, (const uint32_t *)(src_base + t * 128u), 32u);
            copy_u32_8w((uint32_t *)(dst_lo + 0x0800u), (const uint32_t *)(src_base + 2048u + t * 128u), 32u);
        }
        FENCE();
        return;
    }
    auto *vt32 = (uint32_t *)dst_base;
    if (nt < 16u) {
        auto *vz = (volatile uint32_t *)dst_base;
        for (uint32_t w = 0u; w < (6144u >> 2); ++w) {
            vz[w] = 0u;
        }
    }
    for (uint32_t t = 0u; t < nt; ++t) {
        for (uint32_t hh = 0u; hh < 3u; ++hh) {
            const uint32_t s = t * 3u + hh;
            const uint32_t rb = s >> 4;
            const uint32_t r = s & 15u;
            const auto *src = (const uint32_t *)(src_base + hh * 2048u + t * 128u);
            for (uint32_t cb_v = 0u; cb_v < 4u; ++cb_v) {
                copy_u32_8w(vt32 + ((cb_v * 3u + rb) * 16u + r) * 8u, src + cb_v * 8u, 8u);
            }
        }
    }
    FENCE();
}

// Local Wave-3 DSA Stage 2A/2B NCRISC ops (values > NC_PF_NC_OP_GDP_WY_VTILE=12; avoids editing nc_pf_trisc.h!)
constexpr uint32_t kNcOpDsaS2aPack = 14u;
constexpr uint32_t kNcOpDsaS2bCount = 15u;
constexpr uint32_t kNcOpDsaS2bScatter = 16u;

static inline void nc_decode_bm(uint32_t base_l1, uint32_t sq, uint32_t row_bytes, const uint32_t *&bm_out,
                                uint32_t &nb_out) {
    const auto *row = (const uint32_t *)(base_l1 + sq * row_bytes);
    const uint32_t hdr = row[0];
    if ((hdr & 0xFFFFu) == 0u) {
        nb_out = hdr >> 16;
        bm_out = row + 1u;
    } else {
        nb_out = NC_DSA_TOPK;
        bm_out = row;
    }
}

// OP 14: 50/50 BRISC+NCRISC Stage 2A Top-2048 -> (blk<<16 | mask16) pack with (cur_b, cur_m) coalescing!
// NCRISC NEVER touches NOC1; writes packed rows into disjoint L1 slots and signals m._pad0 = sq + 1 for BRISC DMA.
[[gnu::noinline, gnu::optimize("Os,no-tree-loop-distribute-patterns")]] static void
run_dsa_s2a_pack(volatile NcPfNcriscMb &m) {
    const uint32_t cand_pos_l1 = m.src_l1;
    const uint32_t ws_base = m.dst_l1;
    const uint32_t q_beg = m.bs;
    const uint32_t q_end = m.rg;
    const uint32_t cand_cap = m.dram_noc1[0];
    const uint32_t pos_base = m.dram_noc1[1];
    const uint32_t g_blk = m.dram_noc1[2];

    auto *__restrict__ tok_m = (uint16_t *)(ws_base + 0x00000u);
    auto *__restrict__ tok_b = (uint16_t *)(ws_base + 0x10000u);
    const uint32_t pk_base = ws_base + 0x11000u;
    auto *__restrict__ wr_b_arr = (volatile uint32_t *)(ws_base + 0x21000u);

    const uint32_t n_zm = (g_blk + 2u) >> 1;
    auto *__restrict__ tm32 = (uint32_t *)tok_m;
    for (uint32_t zi = 0u; zi < n_zm; ++zi) {
        tm32[zi] = 0u;
    }

    for (uint32_t q = q_beg; q < q_end; ++q) {
        const uint32_t sq = q - q_beg;
        if (pos_base + q + 1u <= NC_DSA_TOPK) {
            wr_b_arr[sq] = 0u;
            FENCE();
            m._pad0 = sq + 1u;
            FENCE();
            continue;
        }
        const auto *__restrict__ src32 = (const uint32_t *)cand_pos_l1 + q * cand_cap;
        uint32_t nb = 0u;
        uint32_t cur_b = ~0u;
        uint32_t cur_m = 0u;
        for (uint32_t i = 0u; i < NC_DSA_TOPK; ++i) {
            const uint32_t p = src32[i];
            const uint32_t b = p >> 4;
            const uint32_t bit = 1u << (p & 15u);
            if (b == cur_b) {
                cur_m |= bit;
            } else {
                if (cur_b != ~0u) {
                    const uint32_t prev = tok_m[cur_b];
                    if (prev == 0u) {
                        tok_b[nb++] = uint16_t(cur_b);
                    }
                    tok_m[cur_b] = uint16_t(prev | cur_m);
                }
                cur_b = b;
                cur_m = bit;
            }
        }
        if (cur_b != ~0u) {
            const uint32_t prev = tok_m[cur_b];
            if (prev == 0u) {
                tok_b[nb++] = uint16_t(cur_b);
            }
            tok_m[cur_b] = uint16_t(prev | cur_m);
        }
        auto *__restrict__ dst32 = (uint32_t *)(pk_base + sq * 8192u);
        uint32_t *__restrict__ out = dst32;
        uint32_t wr_bytes = 8192u;
        if (nb < NC_DSA_TOPK) {
            dst32[0] = (nb << 16);
            out = dst32 + 1u;
            wr_bytes = (((nb + 1u) * 4u) + 63u) & ~63u;
        }
        for (uint32_t k = 0u; k < nb; ++k) {
            const uint32_t b = uint32_t(tok_b[k]);
            out[k] = (b << 16) | uint32_t(tok_m[b]);
            tok_m[b] = 0u;
        }
        wr_b_arr[sq] = wr_bytes;
        FENCE();
        m._pad0 = sq + 1u;
        FENCE();
    }
}

// OP 15: 50/50 BRISC+NCRISC Stage 2B union bitset in 1-cycle LDM stack (bu[512] <= 256K ctx) + 4-word blocked loads!
[[gnu::noinline, gnu::optimize("Os,no-tree-loop-distribute-patterns")]] static void
run_dsa_s2b_count(volatile NcPfNcriscMb &m) {
    const uint32_t base_l1 = m.src_l1;
    auto *__restrict__ out_bu = (uint32_t *)m.dst_l1;
    const uint32_t sq_beg = m.bs;
    const uint32_t sq_end = m.rg;
    const uint32_t row_bytes = m.dram_noc1[0];
    const uint32_t pos_base = m.dram_noc1[1];
    const uint32_t g_blk = m.dram_noc1[2];
    const uint32_t n_uwords = m.dram_noc1[3];

    uint32_t bu[512];
    for (uint32_t w = 0u; w < n_uwords; ++w) {
        bu[w] = 0u;
    }
    for (uint32_t sq = sq_beg; sq < sq_end; ++sq) {
        if (pos_base + sq + 1u <= NC_DSA_TOPK) {
            const uint32_t fw = g_blk >> 5;
            for (uint32_t w = 0u; w < fw; ++w) {
                bu[w] = 0xFFFFFFFFu;
            }
            bu[fw] |= (~0u >> (31u - (g_blk & 31u)));
        } else {
            const uint32_t *bm_raw = nullptr;
            uint32_t nb = 0u;
            nc_decode_bm(base_l1, sq, row_bytes, bm_raw, nb);
            const uint32_t *__restrict__ bm = bm_raw;
            uint32_t i = 0u;
            for (; i + 4u <= nb; i += 4u) {
                const uint32_t b0 = bm[i + 0u] >> 16;
                const uint32_t b1 = bm[i + 1u] >> 16;
                const uint32_t b2 = bm[i + 2u] >> 16;
                const uint32_t b3 = bm[i + 3u] >> 16;
                __asm__ volatile("" ::: "memory");
                bu[b0 >> 5] |= (1u << (b0 & 31u));
                bu[b1 >> 5] |= (1u << (b1 & 31u));
                bu[b2 >> 5] |= (1u << (b2 & 31u));
                bu[b3 >> 5] |= (1u << (b3 & 31u));
            }
            for (; i < nb; ++i) {
                const uint32_t b = bm[i] >> 16;
                bu[b >> 5] |= (1u << (b & 31u));
            }
        }
    }
    for (uint32_t w = 0u; w < n_uwords; ++w) {
        out_bu[w] = bu[w];
    }
    FENCE();
}

// OP 16: 50/50 BRISC+NCRISC Stage 2B G=16 (m.rg!=8, sq=8..15) or G=8 (m.rg==8, sq=4..7) kMqaUm16 zero + scatter!
// 100% disjoint uncached L1 stores from BRISC (left half vs right half of each row)!
[[gnu::noinline, gnu::optimize("Os,no-tree-loop-distribute-patterns")]] static void
run_dsa_s2b_scatter(volatile NcPfNcriscMb &m) {
    const uint32_t base_l1 = m.src_l1;
    auto *__restrict__ um_dst = (uint16_t *)m.dst_l1;
    const auto *__restrict__ b2u = (const uint16_t *)m.items_l1;
    const uint32_t n_union = m.bs;
    const bool is_g8 = (m.rg == 8u);
    const uint32_t sh = is_g8 ? 3u : 4u;
    const uint32_t sq_beg = is_g8 ? 4u : 8u;
    const uint32_t sq_end = is_g8 ? 8u : 16u;
    const uint32_t row_bytes = m.dram_noc1[0];
    const uint32_t pos_base = m.dram_noc1[1];
    const uint32_t g_blk = m.dram_noc1[2];

    auto *__restrict__ um32 = (uint32_t *)um_dst;
    if (is_g8) {
        for (uint32_t u = 0u; u < n_union; ++u) {
            uint32_t *__restrict__ r = um32 + (u << 2);
            r[2] = 0u;
            r[3] = 0u;
        }
    } else {
        for (uint32_t u = 0u; u < n_union; ++u) {
            uint32_t *__restrict__ r = um32 + (u << 3);
            r[4] = 0u;
            r[5] = 0u;
            r[6] = 0u;
            r[7] = 0u;
        }
    }
    for (uint32_t sq = sq_beg; sq < sq_end; ++sq) {
        const uint32_t pos_q = pos_base + sq;
        if (pos_q + 1u <= NC_DSA_TOPK) {
            for (uint32_t b = 0u; b < g_blk; ++b) {
                um_dst[(uint32_t(b2u[b]) << sh) + sq] = 0xFFFFu;
            }
            um_dst[(uint32_t(b2u[g_blk]) << sh) + sq] = uint16_t((1u << ((pos_q & 15u) + 1u)) - 1u);
        } else {
            const uint32_t *bm_raw = nullptr;
            uint32_t nb = 0u;
            nc_decode_bm(base_l1, sq, row_bytes, bm_raw, nb);
            const uint32_t *__restrict__ bm = bm_raw;
            uint16_t *__restrict__ um_col = um_dst + sq;
            uint32_t i = 0u;
            for (; i + 4u <= nb; i += 4u) {
                const uint32_t w0 = bm[i + 0u];
                const uint32_t w1 = bm[i + 1u];
                const uint32_t w2 = bm[i + 2u];
                const uint32_t w3 = bm[i + 3u];
                __asm__ volatile("" ::: "memory");
                const uint32_t u0 = uint32_t(b2u[w0 >> 16]);
                const uint32_t u1 = uint32_t(b2u[w1 >> 16]);
                const uint32_t u2 = uint32_t(b2u[w2 >> 16]);
                const uint32_t u3 = uint32_t(b2u[w3 >> 16]);
                __asm__ volatile("" ::: "memory");
                um_col[u0 << sh] = uint16_t(w0);
                um_col[u1 << sh] = uint16_t(w1);
                um_col[u2 << sh] = uint16_t(w2);
                um_col[u3 << sh] = uint16_t(w3);
            }
            for (; i < nb; ++i) {
                const uint32_t w = bm[i];
                um_col[uint32_t(b2u[w >> 16]) << sh] = uint16_t(w);
            }
        }
    }
    FENCE();
}

} // namespace

extern "C" void worker_5r_main() {
    disable_dcache_and_sg();
    const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
    volatile NcPfNcriscMb &m = nc_mb();
    uint32_t seen = m.go;
    m.done = NC_PF_NCRISC_BOOT_MAGIC;
    FENCE();

    for (;;) {
        uint32_t g = m.go;
        while (g == seen) {
            FENCE();
            g = m.go;
        }
        FENCE();
        seen = g;
        const uint32_t op = m.op;
        if (op == NC_PF_NC_OP_STOP) {
            while (!noc1_id_idle(10u) || !noc1_id_idle(11u) || !noc1_id_idle(12u) || !noc1_id_idle(13u)) {
            }
            FENCE();
            m.done = seen;
            FENCE();
            for (;;) {
            }
        }
        if (op == NC_PF_NC_OP_Z_TRANSPOSE) {
            run_z_transpose(m);
        } else if (op == NC_PF_NC_OP_Y_SCATTER) {
            run_y_scatter(m, self_coord);
        } else if (op == NC_PF_NC_OP_DSA_HIST) {
            run_dsa_hist(m);
        } else if (op == NC_PF_NC_OP_DSA_STREAM) {
            run_dsa_stream(m);
        } else if (op == NC_PF_NC_OP_Z_TRANSPOSE_MT) {
            run_z_transpose_mt(m);
        } else if (op == NC_PF_NC_OP_Y_SCATTER_MT) {
            run_y_scatter_mt(m, self_coord);
        } else if (op == NC_PF_NC_OP_GDP_DEFACE) {
            run_gdp_deface(m);
        } else if (op == NC_PF_NC_OP_GDP_ONRM_REFACE) {
            run_gdp_onrm_reface(m);
        } else if (op == NC_PF_NC_OP_DSA_RADIX_M1) {
            run_dsa_radix_m1(m);
        } else if (op == NC_PF_NC_OP_DSA_PACK_S5) {
            run_dsa_pack_s5(m);
        } else if (op == NC_PF_NC_OP_GDP_WY_VTILE) {
            run_gdp_wy_vtile(m);
        } else if (op == kNcOpDsaS2aPack) {
            run_dsa_s2a_pack(m);
        } else if (op == kNcOpDsaS2bCount) {
            run_dsa_s2b_count(m);
        } else if (op == kNcOpDsaS2bScatter) {
            run_dsa_s2b_scatter(m);
        }
        FENCE();
        m.done = seen;
        FENCE();
    }
}
