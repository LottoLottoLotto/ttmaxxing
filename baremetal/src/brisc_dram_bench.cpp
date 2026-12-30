// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// BRISC driver for 5-RISC lockstep bulk DRAM streaming & unchunked K=2880 (z_dim=180) BFP8/BFP4 microbenchmark.
// Enforces Hard Law #1: ALL DRAM reads on NOC0 (<8 in-flight), ALL DRAM writes on NOC1 static VC (<4 in-flight).
#include <stdint.h>

#include "ckernel_ops.h"
#include "dram_bench.h"
#include "fw.h"

extern "C" void *memset(void *dst, int v, unsigned int n) {
    auto *p = (uint8_t *)dst;
    for (unsigned int i = 0; i < n; ++i) {
        p[i] = uint8_t(v);
    }
    return dst;
}

namespace {

constexpr uint32_t NOC1_BASE = 0xFFB30000u;
constexpr uint32_t NOC_OUTSTANDING_ID_BASE = 0x240u;
constexpr uint32_t NOC_ST_RD_RESP_ADDR = NOC0_BASE + 0x208u;
constexpr uint32_t NOC1_ST_WR_ACK_ADDR = NOC1_BASE + 0x204u;

constexpr uint32_t kSoftReset = 0xFFB121B0u;
constexpr uint32_t kTrisc0Pc = 0xFFB12228u;
constexpr uint32_t kTrisc1Pc = 0xFFB1222Cu;
constexpr uint32_t kTrisc2Pc = 0xFFB12230u;
constexpr uint32_t kTriscPcOvr = 0xFFB12234u;
constexpr uint32_t kNcriscPc = 0xFFB12238u;
constexpr uint32_t kNcriscPcOvr = 0xFFB1223Cu;
constexpr uint32_t kSubResetBits = 0x40000u | 0x7000u;

static inline uint32_t wall_clock() {
    return PHYS_RD32(0xFFB121F0u);
}

static inline void cfg(uint32_t reg, uint32_t value) {
    PHYS_WR32(TENSIX_CFG_BASE + reg * 4u, value);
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

static inline bool noc_id_idle(uint32_t noc, uint32_t id) {
    return (PHYS_RD32(noc + NOC_OUTSTANDING_ID_BASE + id * 4u) & 0xFFu) == 0u;
}

static inline void noc0_read_chunked(uint32_t coord, uint32_t dram_addr, uint32_t l1_addr, uint32_t bytes, uint32_t id,
                                     uint32_t vc, uint32_t &rd_issued) {
    const uint32_t base = NOC0_BASE + 0u * NOC_CMD_BUF_OFFSET;
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        const uint32_t chunk = (rem < 16384u) ? rem : 16384u;
        // Hard Law #1: strictly < 8 in-flight DRAM txns per core (cap at 6 chunks across strips)
        while ((rd_issued - PHYS_RD32(NOC_ST_RD_RESP_ADDR)) >= 6u) {
        }
        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, dram_addr + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, coord);
        PHYS_WR32(base + NOC_RET_ADDR_LO, l1_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, PHYS_RD32(NOC0_BASE + NOC_ID_LOGICAL) & 0xFFFu);
        PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
        PHYS_WR32(base + NOC_CTRL, 0x10u | 0x80u | (vc << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, chunk);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        ++rd_issued;
    }
}

static inline void noc1_write_chunked(uint32_t coord, uint32_t dram_addr, uint32_t l1_addr, uint32_t bytes, uint32_t id,
                                      uint32_t vc, uint32_t &wr_issued) {
    const uint32_t base = NOC1_BASE + 1u * NOC_CMD_BUF_OFFSET;
    for (uint32_t off = 0u; off < bytes; off += 16384u) {
        const uint32_t rem = bytes - off;
        const uint32_t chunk = (rem < 16384u) ? rem : 16384u;
        while (PHYS_RD32(base + NOC_CMD_CTRL)) {
        }
        PHYS_WR32(base + NOC_TARG_ADDR_LO, l1_addr + off);
        PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_TARG_ADDR_HI, PHYS_RD32(NOC1_BASE + NOC_ID_LOGICAL) & 0xFFFu);
        PHYS_WR32(base + NOC_RET_ADDR_LO, dram_addr + off);
        PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
        PHYS_WR32(base + NOC_RET_ADDR_HI, coord);
        PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
        PHYS_WR32(base + NOC_CTRL, 0x2u | 0x10u | 0x80u | (vc << 13));
        PHYS_WR32(base + NOC_AT_LEN_BE, chunk);
        PHYS_WR32(base + NOC_CMD_CTRL, 1u);
        ++wr_issued;
    }
}

static void boot_workers() {
    PHYS_WR32(NOC0_BASE + 0x100u, PHYS_RD32(NOC0_BASE + 0x100u) | (1u << 16));
    PHYS_WR32(NOC1_BASE + 0x100u, PHYS_RD32(NOC1_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC0_BASE + 0x060u, 0xFFFFu);
    PHYS_WR32(NOC1_BASE + 0x060u, 0xFFFFu);

    cfg(0u, 0u);
    for (uint32_t reg = 180u; reg < 184u; ++reg) {
        cfg(reg, 0u);
    }
    cfg(2u, 0x00000000u);
    cfg(13u, 0x00000000u);
    cfg(15u, 0x00000000u);
    cfg(18u, 0x00000001u);
    cfg(20u, 0x00000000u);
    cfg(24u, 0x0000FFFFu);
    cfg(28u, 0x00000100u);
    cfg(50u, 0x00000100u);
    cfg(56u, 0x00100000u);
    cfg(59u, 0x00000100u);
    cfg(68u, 0x00000000u);
    cfg(84u, 0x00400040u);
    cfg(92u, 0x00000000u);
    cfg(113u, 0x00000008u);

    auto *mb_w = (volatile uint32_t *)TT_DB_MB_ADDR;
    for (uint32_t i = 0u; i < sizeof(TtDbMailbox) / 4u; ++i) {
        mb_w[i] = 0u;
    }

    const uint32_t sr0 = PHYS_RD32(kSoftReset);
    PHYS_WR32(kSoftReset, sr0 | kSubResetBits);
    FENCE();

    PHYS_WR32(kNcriscPc, TT_DB_NCRISC_ADDR);
    PHYS_WR32(kTrisc0Pc, TT_DB_TRISC0_ADDR);
    PHYS_WR32(kTrisc1Pc, TT_DB_TRISC1_ADDR);
    PHYS_WR32(kTrisc2Pc, TT_DB_TRISC2_ADDR);
    PHYS_WR32(kTriscPcOvr, 0x7u);
    PHYS_WR32(kNcriscPcOvr, 0x1u);
    cfg(185u, 0xEu);
    FENCE();

    PHYS_WR32(kSoftReset, sr0 & ~kSubResetBits);
    FENCE();

    volatile TtDbMailbox &m = *(volatile TtDbMailbox *)TT_DB_MB_ADDR;
    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.heartbeat[r] == 0u) {
            FENCE();
        }
    }
}

static void setup_mvmul_cfg(uint32_t wfmt, uint32_t num_rows) {
    const uint32_t wdf = (wfmt == TT_DB_WFMT_BFP4) ? uint32_t(DataFormat::BFP4) : uint32_t(DataFormat::BFP8);
    const uint32_t bf16 = uint32_t(DataFormat::BF16);
    const uint32_t fp32 = uint32_t(DataFormat::FP32);
    cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
    cfg(12u, 64u << 16);
    cfg(18u, 1u);
    cfg(64u, (16u << 16) | 0x10u | wdf);
    cfg(68u, 0u);
    cfg(70u, 0x00000001u); // FP32 output pack
    cfg(71u, 0u);
    cfg(72u, wdf | (1u << 8)); // transpose = 1 for BFP8/BFP4
    cfg(73u, 0x03u);
    cfg(86u, (16u << 16) | 16u);
    cfg(112u, (((num_rows == 1u) ? 64u : 512u) << 16) | 0x10u | bf16);
    cfg(120u, bf16);
    cfg(121u, 0x03u);
    (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
    FENCE();
}

static void run_read_noc0(const TtDbDesc &d) {
    const uint32_t total = d.num_strips * d.iters;
    const uint32_t vc = d.vc & 3u;
    uint32_t issued = 0u;
    uint32_t landed = 0u;
    uint32_t rd_issued = PHYS_RD32(NOC_ST_RD_RESP_ADDR);
    uint32_t slot_rd_target[TT_DB_W_RING_SLOTS]{};
    // Hard Law #1: <= 6 in-flight DRAM txns per core enforced inside noc0_read_chunked.
    const uint32_t max_inflight = (d.strip_bytes > 32768u) ? 2u : 4u;
    while (landed < total) {
        while (issued < total && (issued - landed) < max_inflight) {
            const uint32_t s = issued % d.num_strips;
            const uint32_t slot = issued & (TT_DB_W_RING_SLOTS - 1u);
            noc0_read_chunked(d.dram_noc0, d.src_dram_addr + s * d.strip_bytes,
                              TT_DB_W_RING_ADDR + slot * TT_DB_W_RING_STRIDE, d.strip_bytes, slot, vc, rd_issued);
            slot_rd_target[slot] = rd_issued;
            ++issued;
        }
        while (landed < issued) {
            const uint32_t lslot = landed & (TT_DB_W_RING_SLOTS - 1u);
            if ((int32_t)(PHYS_RD32(NOC_ST_RD_RESP_ADDR) - slot_rd_target[lslot]) < 0 ||
                !noc_id_idle(NOC0_BASE, lslot)) {
                break;
            }
            ++landed;
        }
    }
}

static void run_write_noc1(const TtDbDesc &d) {
    const uint32_t total = d.num_strips * d.iters;
    const uint32_t vc = d.vc & 3u;
    uint32_t issued = 0u;
    uint32_t landed = 0u;
    uint32_t wr_issued = PHYS_RD32(NOC1_ST_WR_ACK_ADDR);
    uint32_t slot_wr_target[TT_DB_OUT_RING_SLOTS]{};
    // Hard Law #1: <= 3 in-flight DRAM writes per core on NOC1 static VC!
    while (landed < total) {
        while (issued < total && (issued - landed) < 3u) {
            const uint32_t s = issued % d.num_strips;
            const uint32_t slot = issued & (TT_DB_OUT_RING_SLOTS - 1u);
            noc1_write_chunked(d.dram_noc1, d.dst_dram_addr + s * d.strip_bytes,
                               TT_DB_OUT_RING_ADDR + slot * TT_DB_OUT_RING_STRIDE, d.strip_bytes, 10u + slot, vc,
                               wr_issued);
            slot_wr_target[slot] = wr_issued;
            ++issued;
        }
        while (landed < issued) {
            const uint32_t lslot = landed & (TT_DB_OUT_RING_SLOTS - 1u);
            if ((int32_t)(PHYS_RD32(NOC1_ST_WR_ACK_ADDR) - slot_wr_target[lslot]) < 0 ||
                !noc_id_idle(NOC1_BASE, 10u + lslot)) {
                break;
            }
            ++landed;
        }
    }
}

static void run_lockstep_mvmul(const TtDbDesc &d, uint32_t &worker_seq) {
    volatile TtDbMailbox &m = *(volatile TtDbMailbox *)TT_DB_MB_ADDR;
    setup_mvmul_cfg(d.wfmt, d.num_rows);

    const uint32_t total = d.num_strips * d.iters;
    const uint32_t out_bytes = d.num_rows * 64u;
    const uint32_t vc = d.vc & 3u;

    m.cmd = TT_DB_CMD_LOCKSTEP_MVMUL;
    m.num_strips = total;
    m.k_tiles = d.k_tiles;
    m.wfmt = d.wfmt;
    m.num_rows = d.num_rows;
    m.out_bytes = out_bytes;
    m.write_dram = d.write_dram;
    m.dram_noc1 = d.dram_noc1;
    m.dst_dram_addr = d.dst_dram_addr;
    m.vc = vc;
    m.w_ready = 0u;
    m.w_free = 0u;
    m.out_ready = 0u;
    m.out_free = 0u;
    FENCE();
    const uint32_t seq = ++worker_seq;
    m.go = seq;
    FENCE();

    const uint32_t max_inflight = (d.strip_bytes > 32768u) ? 2u : 4u;
    uint32_t issued = 0u;
    uint32_t landed = 0u;
    uint32_t rd_issued = PHYS_RD32(NOC_ST_RD_RESP_ADDR);
    uint32_t slot_rd_target[TT_DB_W_RING_SLOTS]{};
    while (landed < total) {
        while (issued < total && (issued - landed) < max_inflight &&
               (issued < TT_DB_W_RING_SLOTS || m.w_free > (issued - TT_DB_W_RING_SLOTS))) {
            const uint32_t s = issued % d.num_strips;
            const uint32_t slot = issued & (TT_DB_W_RING_SLOTS - 1u);
            noc0_read_chunked(d.dram_noc0, d.src_dram_addr + s * d.strip_bytes,
                              TT_DB_W_RING_ADDR + slot * TT_DB_W_RING_STRIDE, d.strip_bytes, slot, vc, rd_issued);
            slot_rd_target[slot] = rd_issued;
            ++issued;
        }
        while (landed < issued) {
            const uint32_t lslot = landed & (TT_DB_W_RING_SLOTS - 1u);
            if ((int32_t)(PHYS_RD32(NOC_ST_RD_RESP_ADDR) - slot_rd_target[lslot]) < 0 ||
                !noc_id_idle(NOC0_BASE, lslot)) {
                break;
            }
            ++landed;
            m.w_ready = landed;
            FENCE();
        }
    }

    for (uint32_t r = 1u; r <= 4u; ++r) {
        while (m.done[r] != seq) {
            FENCE();
        }
    }
}

} // namespace

extern "C" void brisc_main() {
    disable_dcache_and_sg();
    boot_workers();

    volatile TtDbDesc &desc = *(volatile TtDbDesc *)TT_DB_DESC_ADDR;
    uint32_t seen = 0u;
    uint32_t worker_seq = 0u;
    for (;;) {
        FENCE();
        const uint32_t go = desc.go;
        if (go == seen) {
            continue;
        }
        if (desc.cmd == TT_DB_CMD_STOP) {
            volatile TtDbMailbox &m = *(volatile TtDbMailbox *)TT_DB_MB_ADDR;
            m.cmd = TT_DB_CMD_STOP;
            FENCE();
            m.go = ++worker_seq;
            FENCE();
            for (uint32_t r = 1u; r <= 4u; ++r) {
                while (m.done[r] != worker_seq) {
                    FENCE();
                }
            }
            desc.done = seen = go;
            FENCE();
            for (;;) {
            }
        }

        TtDbDesc d{};
        const auto *src = (const volatile uint32_t *)TT_DB_DESC_ADDR;
        auto *dst = (uint32_t *)&d;
        for (uint32_t i = 0u; i < sizeof(d) / 4u; ++i) {
            dst[i] = src[i];
        }

        const uint32_t t0 = wall_clock();
        if (d.cmd == TT_DB_CMD_READ_NOC0) {
            run_read_noc0(d);
        } else if (d.cmd == TT_DB_CMD_WRITE_NOC1) {
            run_write_noc1(d);
        } else if (d.cmd == TT_DB_CMD_LOCKSTEP_MVMUL) {
            run_lockstep_mvmul(d, worker_seq);
        }
        const uint32_t elapsed = wall_clock() - t0;
        desc.cycles = elapsed;
        FENCE();
        desc.done = seen = go;
        FENCE();
    }
}
