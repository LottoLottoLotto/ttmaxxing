// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Resident BRISC on-chip overlay trampoline at L1 0x17F000..0x17FC00 (mailbox at 0x17FC00..0x180000).
// Enforces Hard Laws #1, #3, #5 and NIU_CFG_0 bit-16 invariant:
// - All DRAM reads on NOC0 (<8 in-flight), DRAM saves on NOC1 static VC (<4 in-flight).
// - Preserves ARC throttle scratch [0x10..0x20) on all zero/read/save transfers.
// - Supports up to 4 harvested column multicast rectangles (12-col QB2, Galaxy, arbitrary harvesting).
// - Configures NCRISC + TRISC0..2 reset PCs, flushes all 5 I-caches, barriers, and enters target overlay.

#include <stddef.h>
#include <stdint.h>

#include "nc_tramp.h"

namespace {

#define PHYS_RD32(addr) (*(volatile uint32_t *)(addr))
#define PHYS_WR32(addr, data) (*(volatile uint32_t *)(addr) = (data))
#define FENCE() __asm__ volatile("fence rw, rw" ::: "memory")

constexpr uint32_t TENSIX_CFG_BASE = 0xFFEF0000u;
constexpr uint32_t SOFT_RESET_ADDR = 0xFFB121B0u;
constexpr uint32_t RESET_OTHER_RISCS = 0x47000u; // NCRISC + TRISC0..2 held in reset; BRISC stays alive
constexpr uint32_t TRISC_RESET_PC_ADDR = 0xFFB12228u;
constexpr uint32_t TRISC_RESET_PC_OVR = 0xFFB12234u;
constexpr uint32_t NCRISC_RESET_PC_ADDR = 0xFFB12238u;
constexpr uint32_t NCRISC_RESET_PC_OVR = 0xFFB1223Cu;
constexpr uint32_t WALL_CLOCK_LO = 0xFFB121F0u;

constexpr uint32_t NOC0_BASE = 0xFFB20000u;
constexpr uint32_t NOC1_BASE = 0xFFB30000u;
constexpr uint32_t NOC_CMD_BUF_OFFSET = 0x800u;
constexpr uint32_t NOC_TARG_ADDR_LO = 0x000u;
constexpr uint32_t NOC_TARG_ADDR_MID = 0x004u;
constexpr uint32_t NOC_TARG_ADDR_HI = 0x008u;
constexpr uint32_t NOC_RET_ADDR_LO = 0x00Cu;
constexpr uint32_t NOC_RET_ADDR_MID = 0x010u;
constexpr uint32_t NOC_RET_ADDR_HI = 0x014u;
constexpr uint32_t NOC_PACKET_TAG = 0x018u;
constexpr uint32_t NOC_CTRL = 0x01Cu;
constexpr uint32_t NOC_AT_LEN_BE = 0x020u;
constexpr uint32_t NOC_AT_DATA = 0x028u;
constexpr uint32_t NOC_CMD_CTRL = 0x040u;
constexpr uint32_t NOC_ID_LOGICAL = 0x148u;
constexpr uint32_t NOC_STATUS_BASE = 0x200u;
constexpr uint32_t NOC_ST_AT_RESP = 0x0u;
constexpr uint32_t NOC_ST_WR_ACK = 0x1u;
constexpr uint32_t NOC_ST_RD_RESP = 0x2u;
constexpr uint32_t NOC_ST_POSTED_SENT = 0xBu;

constexpr uint32_t BUF_RD = 0u;
constexpr uint32_t BUF_WR = 1u;
constexpr uint32_t BUF_AT = 2u;
constexpr uint32_t BUF_MC = 3u;
constexpr uint32_t PIECE = 16384u;

struct TrampNoc {
    uint32_t noc0_coord;
    uint32_t noc1_coord;
    uint32_t reads_issued;
    uint32_t writes1_issued;
    uint32_t atomics_issued;
    uint32_t posted_issued;
};

inline void configure_csr() {
    __asm__ volatile(R"ASM(
        csrrsi zero, 0x7c0, 0x2
        fence rw, rw
        li t1, 0x40008
        csrs 0x7c0, t1
        csrrci zero, 0x7c0, 0x2
        fence rw, rw
    )ASM" ::
                         : "t1", "memory");
}

inline void noc_wr(uint32_t noc_base, uint32_t buf, uint32_t reg, uint32_t val) {
    PHYS_WR32(noc_base + buf * NOC_CMD_BUF_OFFSET + reg, val);
}

inline void noc_wait_buf(uint32_t noc_base, uint32_t buf) {
    while (PHYS_RD32(noc_base + buf * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {
    }
}

inline uint32_t noc_st(uint32_t noc_base, uint32_t idx) {
    return PHYS_RD32(noc_base + NOC_STATUS_BASE + idx * 4u);
}

void drain_both_nocs() {
    for (uint32_t n = 0u; n < 2u; ++n) {
        const uint32_t base = n == 0u ? NOC0_BASE : NOC1_BASE;
        for (uint32_t b = 0u; b < 4u; ++b) {
            noc_wait_buf(base, b);
        }
    }
    FENCE();
}

void noc_init(TrampNoc &n, uint32_t at_ret_addr) {
    // Enforce NIU_CFG_0 bit-16 invariant: NOC0=1 (matches brisc.cpp), NOC1=0.
    PHYS_WR32(NOC0_BASE + 0x100u, PHYS_RD32(NOC0_BASE + 0x100u) | (1u << 16));
    PHYS_WR32(NOC1_BASE + 0x100u, PHYS_RD32(NOC1_BASE + 0x100u) & ~(1u << 16));
    PHYS_WR32(NOC0_BASE + 0x060u, 0xFFFFu);
    PHYS_WR32(NOC1_BASE + 0x060u, 0xFFFFu);

    n.noc0_coord = PHYS_RD32(NOC0_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    n.noc1_coord = PHYS_RD32(NOC1_BASE + NOC_ID_LOGICAL) & 0xFFFu;
    drain_both_nocs();

    // NOC0 Read buf 0 (non-posted read)
    noc_wr(NOC0_BASE, BUF_RD, NOC_CTRL, 0x10u);
    noc_wr(NOC0_BASE, BUF_RD, NOC_TARG_ADDR_MID, 0u);
    noc_wr(NOC0_BASE, BUF_RD, NOC_RET_ADDR_MID, 0u);
    noc_wr(NOC0_BASE, BUF_RD, NOC_RET_ADDR_HI, n.noc0_coord);
    noc_wr(NOC0_BASE, BUF_RD, NOC_PACKET_TAG, 0u);

    // NOC1 Write buf 1 (Hard Law #1: static VC 1 non-posted DRAM write)
    noc_wr(NOC1_BASE, BUF_WR, NOC_CTRL, 0x02u | 0x10u | 0x80u | (1u << 13));
    noc_wr(NOC1_BASE, BUF_WR, NOC_TARG_ADDR_MID, 0u);
    noc_wr(NOC1_BASE, BUF_WR, NOC_TARG_ADDR_HI, n.noc1_coord);
    noc_wr(NOC1_BASE, BUF_WR, NOC_RET_ADDR_MID, 0u);
    noc_wr(NOC1_BASE, BUF_WR, NOC_PACKET_TAG, 0u);

    // NOC0 Atomic buf 2
    noc_wr(NOC0_BASE, BUF_AT, NOC_TARG_ADDR_MID, 0u);
    noc_wr(NOC0_BASE, BUF_AT, NOC_RET_ADDR_LO, at_ret_addr);
    noc_wr(NOC0_BASE, BUF_AT, NOC_RET_ADDR_MID, 0u);
    noc_wr(NOC0_BASE, BUF_AT, NOC_RET_ADDR_HI, n.noc0_coord);
    noc_wr(NOC0_BASE, BUF_AT, NOC_PACKET_TAG, 0u);

    // NOC0 Multicast buf 3
    noc_wr(NOC0_BASE, BUF_MC, NOC_TARG_ADDR_MID, 0u);
    noc_wr(NOC0_BASE, BUF_MC, NOC_TARG_ADDR_HI, n.noc0_coord);
    noc_wr(NOC0_BASE, BUF_MC, NOC_RET_ADDR_MID, 0u);
    noc_wr(NOC0_BASE, BUF_MC, NOC_PACKET_TAG, 0u);

    n.reads_issued = noc_st(NOC0_BASE, NOC_ST_RD_RESP);
    n.writes1_issued = noc_st(NOC1_BASE, NOC_ST_WR_ACK);
    n.atomics_issued = noc_st(NOC0_BASE, NOC_ST_AT_RESP);
    n.posted_issued = noc_st(NOC0_BASE, NOC_ST_POSTED_SENT);
}

void noc0_read(TrampNoc &n, uint32_t src_coord, uint32_t src_addr, uint32_t dst_l1, uint32_t bytes) {
    for (uint32_t at = 0u; at < bytes; at += PIECE) {
        // Hard Law #1: keep < 8 in-flight DRAM reads per core (cap at 4)
        while ((n.reads_issued - noc_st(NOC0_BASE, NOC_ST_RD_RESP)) >= 4u) {
        }
        const uint32_t chunk = bytes - at < PIECE ? bytes - at : PIECE;
        noc_wait_buf(NOC0_BASE, BUF_RD);
        noc_wr(NOC0_BASE, BUF_RD, NOC_TARG_ADDR_LO, src_addr + at);
        noc_wr(NOC0_BASE, BUF_RD, NOC_TARG_ADDR_HI, src_coord);
        noc_wr(NOC0_BASE, BUF_RD, NOC_RET_ADDR_LO, dst_l1 + at);
        noc_wr(NOC0_BASE, BUF_RD, NOC_AT_LEN_BE, chunk);
        noc_wr(NOC0_BASE, BUF_RD, NOC_CMD_CTRL, 1u);
        ++n.reads_issued;
    }
}

void noc1_write(TrampNoc &n, uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes) {
    for (uint32_t at = 0u; at < bytes; at += PIECE) {
        // Hard Law #1: keep <= 3 in-flight DRAM writes per core on NOC1
        while ((n.writes1_issued - noc_st(NOC1_BASE, NOC_ST_WR_ACK)) >= 3u) {
        }
        const uint32_t chunk = bytes - at < PIECE ? bytes - at : PIECE;
        noc_wait_buf(NOC1_BASE, BUF_WR);
        noc_wr(NOC1_BASE, BUF_WR, NOC_TARG_ADDR_LO, src_l1 + at);
        noc_wr(NOC1_BASE, BUF_WR, NOC_RET_ADDR_LO, dst_addr + at);
        noc_wr(NOC1_BASE, BUF_WR, NOC_RET_ADDR_HI, dst_coord);
        noc_wr(NOC1_BASE, BUF_WR, NOC_AT_LEN_BE, chunk);
        noc_wr(NOC1_BASE, BUF_WR, NOC_CMD_CTRL, 1u);
        ++n.writes1_issued;
    }
}

void noc0_read_barrier(const TrampNoc &n) {
    while (noc_st(NOC0_BASE, NOC_ST_RD_RESP) != n.reads_issued) {
    }
    FENCE();
}

void noc1_write_barrier(const TrampNoc &n) {
    while (noc_st(NOC1_BASE, NOC_ST_WR_ACK) != n.writes1_issued) {
    }
    FENCE();
}

void noc0_atomic_inc(TrampNoc &n, uint32_t coord, uint32_t addr) {
    noc_wait_buf(NOC0_BASE, BUF_AT);
    noc_wr(NOC0_BASE, BUF_AT, NOC_TARG_ADDR_LO, addr);
    noc_wr(NOC0_BASE, BUF_AT, NOC_TARG_ADDR_HI, coord);
    noc_wr(NOC0_BASE, BUF_AT, NOC_CTRL, 0x80u | (1u << 13) | 0x10u | 0x1u);
    noc_wr(NOC0_BASE, BUF_AT, NOC_AT_LEN_BE, (1u << 12) | (31u << 2) | ((addr >> 2) & 0x3u));
    noc_wr(NOC0_BASE, BUF_AT, NOC_AT_DATA, 1u);
    noc_wr(NOC0_BASE, BUF_AT, NOC_CMD_CTRL, 1u);
    ++n.atomics_issued;
}

void noc0_atomic_barrier(const TrampNoc &n) {
    while (noc_st(NOC0_BASE, NOC_ST_AT_RESP) != n.atomics_issued) {
    }
    FENCE();
}

void noc0_mcast_rects(TrampNoc &n, const volatile NcTrampMailbox *mb, uint32_t src_l1, uint32_t dst_l1, uint32_t bytes) {
    const uint32_t nr = mb->num_rects;
    const uint32_t ctrl = 0x02u | 0x80u | (4u << 13) | 0x20u | 0x100u; // posted mcast, src excluded
    for (uint32_t r = 0u; r < nr; ++r) {
        const uint32_t encoding = mb->grid_rects[r];
        if (encoding == 0u) {
            continue;
        }
        noc_wait_buf(NOC0_BASE, BUF_MC);
        noc_wr(NOC0_BASE, BUF_MC, NOC_CTRL, ctrl);
        noc_wr(NOC0_BASE, BUF_MC, NOC_TARG_ADDR_LO, src_l1);
        noc_wr(NOC0_BASE, BUF_MC, NOC_RET_ADDR_LO, dst_l1);
        noc_wr(NOC0_BASE, BUF_MC, NOC_RET_ADDR_HI, encoding);
        noc_wr(NOC0_BASE, BUF_MC, NOC_AT_LEN_BE, bytes);
        noc_wr(NOC0_BASE, BUF_MC, NOC_CMD_CTRL, 1u);
        ++n.posted_issued;
    }
    while (noc_st(NOC0_BASE, NOC_ST_POSTED_SENT) != n.posted_issued) {
    }
    FENCE();
}

void read_skip_arc(TrampNoc &n, uint32_t dram_coord, uint32_t dram_addr, uint32_t l1_addr, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    const uint32_t end = l1_addr + bytes;
    if (l1_addr < 0x20u && end > 0x10u) {
        if (l1_addr < 0x10u) {
            const uint32_t n0 = (end < 0x10u ? end : 0x10u) - l1_addr;
            noc0_read(n, dram_coord, dram_addr, l1_addr, n0);
        }
        if (end > 0x20u) {
            const uint32_t skip = 0x20u - l1_addr;
            noc0_read(n, dram_coord, dram_addr + skip, 0x20u, end - 0x20u);
        }
    } else {
        noc0_read(n, dram_coord, dram_addr, l1_addr, bytes);
    }
}

void write_skip_arc(TrampNoc &n, uint32_t dram_noc1, uint32_t dram_addr, uint32_t l1_addr, uint32_t bytes) {
    if (bytes == 0u) {
        return;
    }
    const uint32_t end = l1_addr + bytes;
    if (l1_addr < 0x20u && end > 0x10u) {
        if (l1_addr < 0x10u) {
            const uint32_t n0 = (end < 0x10u ? end : 0x10u) - l1_addr;
            noc1_write(n, dram_noc1, dram_addr, l1_addr, n0);
        }
        if (end > 0x20u) {
            const uint32_t skip = 0x20u - l1_addr;
            noc1_write(n, dram_noc1, dram_addr + skip, 0x20u, end - 0x20u);
        }
    } else {
        noc1_write(n, dram_noc1, dram_addr, l1_addr, bytes);
    }
}

void zero_skip_arc(TrampNoc &n, uint32_t dram_coord, uint32_t zero_dram_addr, uint32_t l1_addr, uint32_t bytes) {
    uint32_t at = 0u;
    while (at < bytes) {
        const uint32_t cur = l1_addr + at;
        uint32_t chunk = bytes - at;
        if (chunk > NC_TRAMP_ZERO_BUF_BYTES) {
            chunk = NC_TRAMP_ZERO_BUF_BYTES;
        }
        if (cur < 0x10u && cur + chunk > 0x10u) {
            chunk = 0x10u - cur;
        } else if (cur >= 0x10u && cur < 0x20u) {
            const uint32_t skip = 0x20u - cur;
            at += skip < (bytes - at) ? skip : (bytes - at);
            continue;
        }
        noc0_read(n, dram_coord, zero_dram_addr, cur, chunk);
        at += chunk;
    }
}

void icache_invalidate_all(uint32_t sim) {
    volatile uint32_t *reg = (volatile uint32_t *)(TENSIX_CFG_BASE + 185u * 4u);
    *reg = 0x1Fu;
    if (sim == 0u) {
        uint32_t v;
        __asm__ volatile("lw %0, (%1)\n\t"
                         "and x0, x0, %0"
                         : "=&r"(v)
                         : "r"(reg)
                         : "memory");
    }
    FENCE();
}

void grid_barrier(volatile NcTrampMailbox *mb, TrampNoc &n) {
    const uint32_t seq = mb->barrier_seq + 1u;
    mb->barrier_seq = seq;
    const uint32_t want = mb->barrier_count + mb->chip_tiles;
    noc0_atomic_inc(n, mb->root_coord, NC_TRAMP_MAILBOX_ADDR + offsetof(NcTrampMailbox, barrier_arrive));
    noc0_atomic_barrier(n);
    if (mb->tile_index == 0u) {
        while (mb->barrier_arrive != want) {
            FENCE();
        }
        mb->barrier_release[0] = seq;
        mb->barrier_release[1] = seq;
        mb->barrier_release[2] = seq;
        mb->barrier_release[3] = seq;
        FENCE();
        if (mb->chip_tiles > 1u) {
            noc0_mcast_rects(n, mb, NC_TRAMP_MAILBOX_ADDR + offsetof(NcTrampMailbox, barrier_release),
                             NC_TRAMP_MAILBOX_ADDR + offsetof(NcTrampMailbox, barrier_release), 16u);
        }
    } else {
        while (mb->barrier_release[0] != seq) {
            FENCE();
        }
    }
    mb->barrier_count = want;
}

} // namespace

extern "C" void tramp_main(uint32_t is_reentry) {
    volatile NcTrampMailbox *mb = (volatile NcTrampMailbox *)NC_TRAMP_MAILBOX_ADDR;
    PHYS_WR32(SOFT_RESET_ADDR, RESET_OTHER_RISCS);
    (void)PHYS_RD32(SOFT_RESET_ADDR);
    PHYS_WR32(TENSIX_CFG_BASE + 220u * 4u, 0u);
    PHYS_WR32(TRISC_RESET_PC_OVR, 0u);
    PHYS_WR32(NCRISC_RESET_PC_OVR, 0u);
    configure_csr();
    drain_both_nocs();

    TrampNoc noc;
    noc_init(noc, NC_TRAMP_MAILBOX_ADDR + offsetof(NcTrampMailbox, at_ret));

    if (is_reentry == 0u) {
        icache_invalidate_all(mb->sim);
        grid_barrier(mb, noc);
        mb->active_overlay = NC_TRAMP_OVL_IDLE;
        if (mb->tile_index == 0u) {
            FENCE();
            mb->booted = NC_TRAMP_MAGIC;
            FENCE();
        }
    } else {
        grid_barrier(mb, noc);
        mb->active_overlay = NC_TRAMP_OVL_IDLE;
        if (mb->tile_index == 0u) {
            FENCE();
            mb->yield_seq = mb->yield_seq + 1u;
            FENCE();
        }
    }

    uint32_t seen = mb->seen_seq;
    for (;;) {
        while (mb->cmd.cmd_seq == seen) {
            FENCE();
        }
        const uint32_t t0 = PHYS_RD32(WALL_CLOCK_LO);
        seen = mb->cmd.cmd_seq;
        FENCE();
        const uint32_t bundle_dram = mb->cmd.bundle_dram_addr;
        const uint32_t target_ovl = mb->cmd.target_overlay;
        const uint32_t flags = mb->cmd.flags;

        if (mb->tile_index == 0u && mb->chip_tiles > 1u) {
            mb->cmd_stage.bundle_dram_addr = bundle_dram;
            mb->cmd_stage.target_overlay = target_ovl;
            mb->cmd_stage.flags = flags;
            mb->cmd_stage.cmd_seq = seen;
            FENCE();
            noc0_mcast_rects(noc, mb, NC_TRAMP_MAILBOX_ADDR + offsetof(NcTrampMailbox, cmd_stage),
                             NC_TRAMP_MAILBOX_ADDR + offsetof(NcTrampMailbox, cmd), sizeof(NcTrampCmd));
        }

        mb->seen_seq = seen;

        noc0_read(noc, mb->dram_coord, bundle_dram, NC_TRAMP_MAILBOX_ADDR + offsetof(NcTrampMailbox, bundle),
                  sizeof(NcTrampBundle));
        noc0_read_barrier(noc);

        const volatile NcTrampBundle &b = mb->bundle;
        const uint32_t dram_slot = mb->tile_index >> 3;
        const uint32_t dram_c0 = mb->dram_coord;
        const uint32_t dram_c1 = mb->dram_noc1;

        const uint32_t nsaves = (flags & NC_TRAMP_FLAG_SAVE) != 0u
                                    ? (b.num_saves <= NC_TRAMP_MAX_SAVES ? b.num_saves : NC_TRAMP_MAX_SAVES)
                                    : 0u;
        for (uint32_t i = 0u; i < nsaves; ++i) {
            const uint32_t bytes = b.saves[i].bytes;
            if (bytes != 0u) {
                const uint32_t daddr = b.saves[i].dram_addr + dram_slot * b.saves[i].tile_stride;
                write_skip_arc(noc, dram_c1, daddr, b.saves[i].l1_addr, bytes);
            }
        }
        if (nsaves != 0u) {
            noc1_write_barrier(noc);
        }

        const uint32_t nzeros = b.num_zeros <= NC_TRAMP_MAX_ZEROS ? b.num_zeros : NC_TRAMP_MAX_ZEROS;
        for (uint32_t i = 0u; i < nzeros; ++i) {
            const uint32_t bytes = b.zeros[i].bytes;
            if (bytes != 0u) {
                zero_skip_arc(noc, dram_c0, b.zero_dram_addr, b.zeros[i].l1_addr, bytes);
            }
        }
        if (nzeros != 0u) {
            noc0_read_barrier(noc);
        }

        const uint32_t nloads = b.num_loads <= NC_TRAMP_MAX_LOADS ? b.num_loads : NC_TRAMP_MAX_LOADS;
        for (uint32_t i = 0u; i < nloads; ++i) {
            const uint32_t bytes = b.loads[i].bytes;
            if (bytes != 0u) {
                const uint32_t daddr = b.loads[i].dram_addr + dram_slot * b.loads[i].tile_stride;
                read_skip_arc(noc, dram_c0, daddr, b.loads[i].l1_addr, bytes);
            }
        }
        noc0_read_barrier(noc);

        uint32_t trisc_ovr = 0u;
        for (uint32_t t = 0u; t < 3u; ++t) {
            if (b.trisc_pc[t] != NC_TRAMP_PC_NONE) {
                PHYS_WR32(TRISC_RESET_PC_ADDR + 4u * t, b.trisc_pc[t]);
                trisc_ovr |= (1u << t);
            }
        }
        PHYS_WR32(TRISC_RESET_PC_OVR, trisc_ovr);
        if (b.ncrisc_pc != NC_TRAMP_PC_NONE) {
            PHYS_WR32(NCRISC_RESET_PC_ADDR, b.ncrisc_pc);
            PHYS_WR32(NCRISC_RESET_PC_OVR, 1u);
        } else {
            PHYS_WR32(NCRISC_RESET_PC_OVR, 0u);
        }

        icache_invalidate_all(mb->sim);
        grid_barrier(mb, noc);

        mb->active_overlay = b.overlay_id;
        mb->total_switches = mb->total_switches + 1u;
        if (mb->tile_index == 0u) {
            mb->switch_cycles = PHYS_RD32(WALL_CLOCK_LO) - t0;
            FENCE();
            mb->ack_seq = seen;
            FENCE();
        }

        const uint32_t entry_pc = b.entry_pc;
        const uint32_t release_mask = b.release_mask;
        if (entry_pc != NC_TRAMP_PC_NONE) {
            if (release_mask != 0u) {
                PHYS_WR32(SOFT_RESET_ADDR, RESET_OTHER_RISCS & ~release_mask);
            }
            ((void (*)())entry_pc)();
        }
    }
}
