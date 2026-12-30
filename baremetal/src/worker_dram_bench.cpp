// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-resident 4-RISC worker (NCRISC + TRISC0/1/2) for 5-RISC lockstep bulk DRAM streaming & unchunked K=2880 MVMUL.
#include <stdint.h>

#include "ckernel_ops.h"
#include "dram_bench.h"
#include "fw.h"

#ifndef WORKER_5R_RISC
#error "Define WORKER_5R_RISC = 1..4"
#endif

namespace {

constexpr uint32_t NOC1_BASE = 0xFFB30000u;
constexpr uint32_t NOC_OUTSTANDING_ID_BASE = 0x240u;

static inline volatile TtDbMailbox &mb() {
    return *(volatile TtDbMailbox *)TT_DB_MB_ADDR;
}

static inline void disable_dcache_and_sg() {
    // Hard Law #3 + Blackhole coherence: bit 3 (L1 D-cache) + bit 18 (store-gather, bracketed by bit 1).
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

#if WORKER_5R_RISC != TT_DB_RISC_NCRISC

static inline void set_dma_reg(uint32_t value) {
    tensix_instruction(TT_OP_SETDMAREG(0u, value & 0xFFFFu, 0u, 0u));
    tensix_instruction(TT_OP_SETDMAREG(0u, value >> 16, 0u, 1u));
}

static inline void set_base_pipelined(L1Base base, uint32_t l1_addr) {
    set_dma_reg(l1_addr / 16u - 1u);
    tensix_instruction(TT_OP_WRCFG(0u, 0u, uint32_t(base)));
}

static inline void wait_tensix(uint32_t wait_mask) {
    volatile uint32_t *done = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 63u * sizeof(uint32_t));
    *done = 0u;
    while (*done) {
    }
    tensix_instruction(TT_OP_STALLWAIT(STALL_THCON, wait_mask));
    tensix_instruction(TT_OP_SETDMAREG(0u, 1u, 0u, 126u));
    while (!*done) {
    }
}

[[gnu::noinline, gnu::optimize("Os")]] static void thread_setup() {
    static constexpr uint32_t cleared[] = {0u, 1u, 2u, 3u, 5u, 7u, 11u, 41u, 47u, 48u, 49u, 50u, 51u, 52u, 53u, 54u};
    for (const uint32_t reg : cleared) {
        tensix_instruction(TT_OP_SETC16(reg, 0u));
    }
    tensix_instruction(TT_OP_SETRWC(0u, 0u, 0u, 0u, 0u, 15u));
#if WORKER_5R_RISC == TT_DB_RISC_TRISC0
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
#elif WORKER_5R_RISC == TT_DB_RISC_TRISC1
    TTI_SFPENCC(0u, 0u, 0u, 0u);
    TTI_SETC16(12u, 0x0000u);
    TTI_SETC16(28u, 0x0000u);
    TTI_SETC16(14u, 0x0000u);
    TTI_SETC16(30u, 0x0000u);
    TTI_SETC16(15u, 0x0800u);
    TTI_SETC16(31u, 0x0000u);
    TTI_SETC16(18u, 0x4010u);
    TTI_SETC16(34u, 0x0000u);
    TTI_SETC16(16u, 0x8080u);
    TTI_SETC16(32u, 0x2000u);
    TTI_SETC16(19u, 0x8080u);
    TTI_SETC16(35u, 0x8000u);
    TTI_SETC16(17u, 0x8080u);
    TTI_SETC16(33u, 0x8500u);
    TTI_SETC16(13u, 0x8080u);
    TTI_SETC16(29u, 0x8800u);
#elif WORKER_5R_RISC == TT_DB_RISC_TRISC2
    TTI_SETC16(37u, 0x0000u);
    TTI_SETC16(38u, 0x0004u);
    TTI_SETC16(39u, 0x0820u);
    TTI_SETC16(40u, 0x0041u);
    TTI_SETADCXY(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(4u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(4u, 15u, 0u);
#endif
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1 | WAIT_PACK | WAIT_FPU | WAIT_SFPU);
}

#endif

#if WORKER_5R_RISC == TT_DB_RISC_NCRISC

static inline void noc1_write_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes, uint32_t id,
                                    uint32_t vc) {
    // Hard Law #1: Strict NOC1 static-VC write using dedicated cmd buf 1!
    const uint32_t base = NOC1_BASE + 1u * NOC_CMD_BUF_OFFSET;
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
    PHYS_WR32(base + NOC_TARG_ADDR_LO, src_l1);
    PHYS_WR32(base + NOC_TARG_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_TARG_ADDR_HI, PHYS_RD32(NOC1_BASE + NOC_ID_LOGICAL) & 0xFFFu);
    PHYS_WR32(base + NOC_RET_ADDR_LO, dst_addr);
    PHYS_WR32(base + NOC_RET_ADDR_MID, 0u);
    PHYS_WR32(base + NOC_RET_ADDR_HI, dst_coord);
    PHYS_WR32(base + NOC_PACKET_TAG, id << 10);
    PHYS_WR32(base + NOC_CTRL, 0x2u | 0x10u | 0x80u | (vc << 13));
    PHYS_WR32(base + NOC_AT_LEN_BE, bytes);
    PHYS_WR32(base + NOC_CMD_CTRL, 1u);
    while (PHYS_RD32(base + NOC_CMD_CTRL)) {
    }
}

static inline bool noc1_id_idle(uint32_t id) {
    return (PHYS_RD32(NOC1_BASE + NOC_OUTSTANDING_ID_BASE + id * 4u) & 0xFFu) == 0u;
}

static void run_ncrisc() {
    volatile TtDbMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t out_bytes = m.out_bytes;
    const bool wr = m.write_dram != 0u;
    const uint32_t dst_coord = m.dram_noc1;
    const uint32_t dst_base = m.dst_dram_addr;
    const uint32_t vc = m.vc & 3u;

    uint32_t issued = 0u;
    uint32_t done = 0u;
    while (done < total) {
        // <= 3 in-flight writes on NOC1 (IDs 10..13) so we never exceed ring slots or Hard Law #1!
        while (issued < total && (issued - done) < 3u && m.out_ready > issued) {
            const uint32_t slot = issued & (TT_DB_OUT_RING_SLOTS - 1u);
            if (wr) {
                noc1_write_async(dst_coord, dst_base + issued * out_bytes,
                                 TT_DB_OUT_RING_ADDR + slot * TT_DB_OUT_RING_STRIDE, out_bytes, 10u + slot, vc);
            }
            ++issued;
        }
        while (done < issued && (!wr || noc1_id_idle(10u + (done & (TT_DB_OUT_RING_SLOTS - 1u))))) {
            ++done;
            m.out_free = done;
            FENCE();
        }
    }
}

#elif WORKER_5R_RISC == TT_DB_RISC_TRISC0

static void run_trisc0() {
    volatile TtDbMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t tile_bytes = (m.wfmt == TT_DB_WFMT_BFP4) ? 144u : 272u;
    const bool row1 = (m.num_rows == 1u);

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    tensix_instruction(TT_OP_SEMINIT(15u, 2u, TT_DB_SEM_EMPTY));
    tensix_instruction(TT_OP_SEMINIT(15u, 0u, TT_DB_SEM_FILLED));
    set_base_pipelined(L1Base::Unpack1, TT_DB_X_ACT_ADDR);
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    m.sem_init_done = m.go;
    FENCE();

    for (uint32_t s = 0u; s < total; ++s) {
        while (m.w_ready <= s) {
            FENCE();
        }
        const uint32_t slot = s & (TT_DB_W_RING_SLOTS - 1u);
        const uint32_t w_addr = TT_DB_W_RING_ADDR + slot * TT_DB_W_RING_STRIDE;
        TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 10u);
        TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);

        for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
            const uint32_t rem = k_tiles - first_t;
            const uint32_t ct = (rem < 128u) ? rem : 128u;
            tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
            set_dma_reg((ct << 16) | 16u);
            tensix_instruction(TT_OP_WRCFG(0u, 0u, 65u));
            set_base_pipelined(L1Base::Unpack0, w_addr + first_t * tile_bytes);
            TTI_NOP;
            TTI_NOP;
            TTI_NOP;
            TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 5u);

            for (uint32_t k = 0u; k < ct; k += 4u) {
                TTI_UNPACR(0u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
                TTI_INCADCZW(1u, 0u, 0u, 0u, 4u);
                TTI_UNPACR(1u, 4u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 1u);
            }
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        m.w_free = s + 1u;
        FENCE();
    }
}

#elif WORKER_5R_RISC == TT_DB_RISC_TRISC1

static void run_trisc1() {
    volatile TtDbMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t k_tiles = m.k_tiles;
    const bool row1 = (m.num_rows == 1u);
    const bool lofi = (m.wfmt == TT_DB_WFMT_BFP4);
    const uint32_t bc = row1 ? 1u : 0u;
    const uint32_t n_ph = lofi ? 1u : 2u;
    const uint32_t rep_len = n_ph * 4u;
    const uint32_t quads = k_tiles >> 2;

    tensix_instruction(TT_OP_SETC16(14u, row1 ? 0x0110u : 0x0810u));
    TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    for (uint32_t h = 0u; h < 2u; ++h) {
        const uint32_t d = h ? 64u : 0u;
        tensix_instruction(TT_OP_REPLAY(h ? 8u : 0u, rep_len, 0u, 1u));
        for (uint32_t p = 0u; p < n_ph; ++p) {
            const bool last = (p + 1u == n_ph);
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 0u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 8u));
            tensix_instruction(TT_OP_MVMUL(0u, bc, 2u, d + 0u));
            tensix_instruction(TT_OP_MVMUL(last ? 3u : 0u, bc, last ? 7u : 4u, d + 8u));
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    uint32_t half = 0u;
    const uint32_t lim = row1 ? 4u : 8u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    for (uint32_t s = 0u; s < total; ++s) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 8u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, TT_DB_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_DB_SEM_EMPTY));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb + 1u));
        for (uint32_t q = 0u; q < quads; ++q) {
            tensix_instruction(TT_OP_REPLAY(rep_slot, rep_len, 0u, 0u));
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        for (uint32_t eo = 0u; eo < lim; eo += 2u) {
            tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
            tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
            TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
            tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(TT_DB_SEM_FILLED));
        half ^= 1u;
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif WORKER_5R_RISC == TT_DB_RISC_TRISC2

static void run_trisc2() {
    volatile TtDbMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const bool row1 = (m.num_rows == 1u);

    uint32_t half = 0u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    for (uint32_t s = 0u; s < total; ++s) {
        while (s >= TT_DB_OUT_RING_SLOTS && m.out_free <= (s - TT_DB_OUT_RING_SLOTS)) {
            FENCE();
        }
        const uint32_t slot = s & (TT_DB_OUT_RING_SLOTS - 1u);
        const uint32_t out_addr = TT_DB_OUT_RING_ADDR + slot * TT_DB_OUT_RING_STRIDE;

        tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, TT_DB_SEM_FILLED, 1u));
        tensix_instruction(TT_OP_SEMGET(TT_DB_SEM_FILLED));
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_base_pipelined(L1Base::Pack, out_addr);
        tensix_instruction(TT_OP_SETADC(4u, 0u, 1u, half ? 64u : 0u));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
        if (row1) {
            TTI_PACR(0u, 0u, 0u, 0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 1u);
        } else {
            TTI_PACR(0u, 0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
            TTI_PACR(0u, 0u, 0u, 2u, 0u, 0u, 0xFu, 0u, 0u, 0u, 0u, 1u);
        }
        wait_tensix(WAIT_PACK);
        tensix_instruction(TT_OP_SEMPOST(TT_DB_SEM_EMPTY));
        m.out_ready = s + 1u;
        FENCE();
        half ^= 1u;
    }
}

#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void worker_5r_main() {
    disable_dcache_and_sg();
#if WORKER_5R_RISC != TT_DB_RISC_NCRISC
    thread_setup();
#endif
    volatile TtDbMailbox &m = mb();
    m.heartbeat[WORKER_5R_RISC] = 1u;
    FENCE();

    uint32_t seen = 0u;
    for (;;) {
        FENCE();
        const uint32_t go = m.go;
        if (go == seen) {
            continue;
        }
        if (m.cmd == TT_DB_CMD_STOP) {
            m.done[WORKER_5R_RISC] = go;
            FENCE();
            for (;;) {
            }
        }
#if WORKER_5R_RISC == TT_DB_RISC_NCRISC
        run_ncrisc();
#elif WORKER_5R_RISC == TT_DB_RISC_TRISC0
        run_trisc0();
#elif WORKER_5R_RISC == TT_DB_RISC_TRISC1
        run_trisc1();
#elif WORKER_5R_RISC == TT_DB_RISC_TRISC2
        run_trisc2();
#endif
        FENCE();
        m.done[WORKER_5R_RISC] = seen = go;
        FENCE();
    }
}
