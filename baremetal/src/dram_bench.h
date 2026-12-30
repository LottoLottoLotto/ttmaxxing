// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// L1 layout and descriptors for the 5-RISC lockstep bulk DRAM streaming & unchunked K=3072/K=768 microbenchmark.
#pragma once

#include <stdint.h>

#define TT_DB_RISC_NCRISC 1u
#define TT_DB_RISC_TRISC0 2u
#define TT_DB_RISC_TRISC1 3u
#define TT_DB_RISC_TRISC2 4u

#define TT_DB_CMD_STOP 0xFFFFFFFFu
#define TT_DB_CMD_READ_NOC0 1u
#define TT_DB_CMD_WRITE_NOC1 2u
#define TT_DB_CMD_LOCKSTEP_MVMUL 3u

#define TT_DB_WFMT_BFP8 0u
#define TT_DB_WFMT_BFP4 1u

// Generous L1 map for dram-bench (BRISC in 0..0x40000, ARC 0x10..0x1F reserved).
#define TT_DB_DESC_ADDR 0x040000u
#define TT_DB_X_ACT_ADDR 0x041000u    // <= 49,152 B (8 rows x 3072 BF16 = 192 tiles x 256 B -> 0x41000..0x4D000)
#define TT_DB_W_RING_ADDR 0x050000u   // 4 slots x 53,248 B = 212,992 B (0x050000..0x084000)
#define TT_DB_OUT_RING_ADDR 0x084000u // 4 slots x 16,384 B = 65,536 B (0x084000..0x094000)

#define TT_DB_W_RING_SLOTS 4u
#define TT_DB_W_RING_STRIDE 0x00D000u // 53,248 B (> 52,224 B BFP8 K=3072 strip)
#define TT_DB_OUT_RING_SLOTS 4u
#define TT_DB_OUT_RING_STRIDE 0x004000u // 16,384 B

#define TT_DB_NCRISC_ADDR 0x15F000u
#define TT_DB_TRISC0_ADDR 0x167000u
#define TT_DB_TRISC1_ADDR 0x16F000u
#define TT_DB_TRISC2_ADDR 0x177000u
#define TT_DB_MB_ADDR 0x17D000u
#define TT_DB_SLOT_BYTES 0x008000u
#define TT_DB_TRISC2_BYTES 0x006000u

// Hardware semaphores for TRISC0 -> TRISC1 -> TRISC2 (matching brisc_mm / overlay_decode conventions)
#define TT_DB_SEM_EMPTY (1u << 1)
#define TT_DB_SEM_FILLED (1u << 2)

struct alignas(16) TtDbDesc {
    uint32_t go;
    uint32_t done;
    uint32_t cmd;
    uint32_t cycles;

    uint32_t dram_noc0;
    uint32_t dram_noc1;
    uint32_t src_dram_addr;
    uint32_t dst_dram_addr;

    uint32_t num_strips;  // strips per core per iter
    uint32_t strip_bytes; // e.g. 48960 (BFP8 K=2880) or 25920 (BFP4 K=2880) or 16384 (write)
    uint32_t k_tiles;     // 180 for K=2880
    uint32_t wfmt;        // TT_DB_WFMT_BFP8 or TT_DB_WFMT_BFP4

    uint32_t num_rows; // 1 or 8
    uint32_t iters;
    uint32_t vc;
    uint32_t write_dram; // 1 = NCRISC writes each packed strip to dst_dram_addr on NOC1
};

struct alignas(64) TtDbMailbox {
    uint32_t go;
    uint32_t cmd;
    uint32_t num_strips;
    uint32_t k_tiles;
    uint32_t wfmt;
    uint32_t num_rows;
    uint32_t out_bytes;
    uint32_t write_dram;
    uint32_t dram_noc1;
    uint32_t dst_dram_addr;
    uint32_t vc;
    uint32_t _pad0[5];

    alignas(16) uint32_t w_ready; // BRISC -> TRISC0: count of strips landed in W_RING
    uint32_t _pad1[3];
    alignas(16) uint32_t w_free; // TRISC0 -> BRISC: count of strips unpacked from W_RING
    uint32_t _pad2[3];
    alignas(16) uint32_t out_ready; // TRISC2 -> NCRISC: count of strips packed in OUT_RING
    uint32_t _pad3[3];
    alignas(16) uint32_t out_free; // NCRISC -> TRISC2: count of strips written out of OUT_RING
    uint32_t _pad4[3];
    alignas(16) uint32_t done[5]; // [1..4] ack per RISC
    alignas(16) uint32_t heartbeat[5];
    alignas(16) uint32_t sem_init_done;
};
