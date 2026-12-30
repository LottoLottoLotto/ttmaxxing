// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-resident NCRISC worker for Stage 6 overlay_vision (5-RISC overlap + clean nc_tramp park).
// Disjoint from BRISC NOC0 reads: handles L1 RoPE CS table assembly and future NOC1 write overlap.
#include <stdint.h>

#include "nc_vis_ops.h"

#define PHYS_RD32(addr) (*(volatile uint32_t *)(addr))
#define PHYS_WR32(addr, data)                                                                                          \
    do {                                                                                                               \
        *(volatile uint32_t *)(addr) = (data);                                                                         \
    } while (0)
#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")

namespace {

static inline volatile NcVisNcriscMb &vis_nc_mb() {
    return *(volatile NcVisNcriscMb *)NC_VIS_NCRISC_MB_ADDR;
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

// Assemble CS[n_sub * 16, 128] FP32 in [s][face 0..7][row 0..15][16 FP32] layout from NC_VIS_ROPE_ADDR!
// Runs completely in L1 on NCRISC overlapped with BRISC NOC0 DRAM reads & TRISC RoPE!
[[gnu::noinline, gnu::optimize("O2")]] static void run_build_cs(volatile NcVisNcriscMb &m) {
    const uint32_t tok0 = m.p0;
    const uint32_t n_sub = m.p1;
    const uint32_t w_p = m.p2;
    const uint32_t n_tok_total = m.p3;
    const uint32_t dst_base = m.addr0;
    const auto *cs_h = (const uint32_t *)NC_VIS_ROPE_ADDR;                // [110][64] FP32
    const auto *cs_w = (const uint32_t *)(NC_VIS_ROPE_ADDR + 110u * 256u); // [110][64] FP32

    uint32_t gt = tok0;
    const uint32_t clamped0 = (gt < n_tok_total) ? gt : (n_tok_total - 1u);
    uint32_t ph = clamped0 / w_p;
    uint32_t pw = clamped0 - ph * w_p;

    for (uint32_t s = 0u; s < n_sub; ++s) {
        auto *dst_s = (uint32_t *)(dst_base + s * 8192u);
        for (uint32_t t = 0u; t < 16u; ++t) {
            const uint32_t *sh = cs_h + (ph << 6);
            const uint32_t *sw = cs_w + (pw << 6);
            uint32_t *d_h = dst_s + (t << 4);
            uint32_t *d_w = d_h + 1024u;
            for (uint32_t f = 0u; f < 4u; ++f) {
                const uint32_t *sfh = sh + (f << 4);
                const uint32_t *sfw = sw + (f << 4);
                uint32_t *dfh = d_h + (f << 8);
                uint32_t *dfw = d_w + (f << 8);
                const uint32_t h0 = sfh[0], h1 = sfh[1], h2 = sfh[2], h3 = sfh[3];
                const uint32_t h4 = sfh[4], h5 = sfh[5], h6 = sfh[6], h7 = sfh[7];
                dfh[0] = h0;
                dfh[1] = h1;
                dfh[2] = h2;
                dfh[3] = h3;
                dfh[4] = h4;
                dfh[5] = h5;
                dfh[6] = h6;
                dfh[7] = h7;
                const uint32_t h8 = sfh[8], h9 = sfh[9], h10 = sfh[10], h11 = sfh[11];
                const uint32_t h12 = sfh[12], h13 = sfh[13], h14 = sfh[14], h15 = sfh[15];
                dfh[8] = h8;
                dfh[9] = h9;
                dfh[10] = h10;
                dfh[11] = h11;
                dfh[12] = h12;
                dfh[13] = h13;
                dfh[14] = h14;
                dfh[15] = h15;
                const uint32_t w0 = sfw[0], w1 = sfw[1], w2 = sfw[2], w3 = sfw[3];
                const uint32_t w4 = sfw[4], w5 = sfw[5], w6 = sfw[6], w7 = sfw[7];
                dfw[0] = w0;
                dfw[1] = w1;
                dfw[2] = w2;
                dfw[3] = w3;
                dfw[4] = w4;
                dfw[5] = w5;
                dfw[6] = w6;
                dfw[7] = w7;
                const uint32_t w8 = sfw[8], w9 = sfw[9], w10 = sfw[10], w11 = sfw[11];
                const uint32_t w12 = sfw[12], w13 = sfw[13], w14 = sfw[14], w15 = sfw[15];
                dfw[8] = w8;
                dfw[9] = w9;
                dfw[10] = w10;
                dfw[11] = w11;
                dfw[12] = w12;
                dfw[13] = w13;
                dfw[14] = w14;
                dfw[15] = w15;
            }
            ++gt;
            if (gt < n_tok_total) {
                ++pw;
                if (pw == w_p) {
                    pw = 0u;
                    ++ph;
                }
            }
        }
    }
    FENCE();
}

} // namespace

extern "C" void worker_5r_main() {
    disable_dcache_and_sg();
    volatile NcVisNcriscMb &m = vis_nc_mb();
    uint32_t seen = m.go;
    m.done = NC_VIS_NCRISC_BOOT_MAGIC;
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
        if (op == NC_VIS_NC_OP_STOP) {
            FENCE();
            m.done = seen;
            FENCE();
            for (;;) {
            }
        }
        if (op == NC_VIS_NC_OP_BUILD_CS) {
            run_build_cs(m);
        }
        FENCE();
        m.done = seen;
        FENCE();
    }
}
