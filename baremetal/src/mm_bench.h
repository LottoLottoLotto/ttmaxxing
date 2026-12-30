// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared protocol structs and L1 layout for the 3-TRISC + BRISC 2D-multicast 64x64 matmul engine.
// Supports unified 64-row block weights in BF16 (HiFi2), BFP8 (LoFi / HiFi2), and BFP4 (LoFi).
#pragma once

#include <stdint.h>

#define TT_MM_FMT_BF16 0u
#define TT_MM_FMT_BFP8 1u
#define TT_MM_FMT_BFP4 2u

#define TT_MM_MAX_ROWS 10u
#define TT_MM_MAX_COLS 14u
#define TT_MM_DRAM_CHANNELS 8u
#define TT_MM_FACE_BYTES 2048u        // 64 x 16 BF16 face (4 x 16x16 BF16 faces)
#define TT_MM_FP32_BLOCK_BYTES 16384u // 64 x 64 FP32 block
#define TT_MM_BF16_BLOCK_BYTES 8192u  // 64 x 64 BF16 block

// Generous L1 code windows for TRISC0/1/2 (Hard Law: 16-32 KiB per TRISC, no IRAM tetris!).
#ifdef TT_MM_PREFILL_LAYOUT
#define TT_MM_TRISC_SLOT_BYTES 0x8000u // 32 KiB per TRISC!
#define TT_MM_TRISC0_ADDR 0x15F000u
#define TT_MM_TRISC1_ADDR 0x167000u
#define TT_MM_TRISC2_ADDR 0x16F000u
#define TT_MM_TRISC_MAILBOX(i) (TT_MM_TRISC0_ADDR + ((i) + 1u) * TT_MM_TRISC_SLOT_BYTES - 32u)
#define TT_MM_DESC_ADDR 0x177000u
#define TT_MM_SYNC_ADDR 0x178000u
#define TT_MM_DATA_ADDR 0x050000u
#else
#define TT_MM_TRISC_SLOT_BYTES 0x4000u // 16 KiB per TRISC in standalone bench
#define TT_MM_TRISC0_ADDR 0x8000u
#define TT_MM_TRISC1_ADDR 0xC000u
#define TT_MM_TRISC2_ADDR 0x10000u
#define TT_MM_TRISC_MAILBOX(i) (TT_MM_TRISC0_ADDR + ((i) + 1u) * TT_MM_TRISC_SLOT_BYTES - 32u)
#define TT_MM_DESC_ADDR 0x14000u
#define TT_MM_SYNC_ADDR 0x15000u
#define TT_MM_DATA_ADDR 0x18000u
#endif

#define TT_MM_CMD_STOP 0xFFFFFFFFu
#define TT_MM_TRISC_PARK 0xFFFFFFFFu
#define TT_MM_TRISC_SETUP 1u
#define TT_MM_TRISC_RUN 2u
#define TT_MM_TRISC_MACRO_INIT 3u

// Tensix hardware semaphores (one-hot bitmasks for SEMINIT/SEMWAIT/SEMGET/SEMPOST).
#define TT_MM_SEM_EMPTY (1u << 0)
#define TT_MM_SEM_FILLED (1u << 1)
#define TT_MM_SEM_RELOAD (1u << 2)
#define TT_MM_SEM_LOADED (1u << 3)
#define TT_MM_SEM_HALF_FREE (1u << 4)

#define TT_MM_UNPACKED_GPR 2u
#define TT_MM_SEQ_MASK 0x3FFFu

struct TtMmTriscMailbox {
    uint32_t seq;
    uint32_t command;
    uint32_t args[5];
    uint32_t done;
};
static_assert(sizeof(TtMmTriscMailbox) == 32u);

struct alignas(16) TtMmSyncWord {
    uint32_t value;
    uint32_t pad[3];
};

struct TtMmSync {
    TtMmSyncWord a_ready;
    TtMmSyncWord w_ready;
    TtMmSyncWord a_flag[2];
    TtMmSyncWord w_flag[2];
    TtMmSyncWord a_free[TT_MM_MAX_COLS];
    TtMmSyncWord w_free[TT_MM_MAX_ROWS];
    TtMmSyncWord free_scratch[2];
    TtMmSyncWord stages_free;
    TtMmSyncWord out_ready;
};
static_assert(sizeof(TtMmSync) <= 0x1000u);

// Per-core static + command descriptor written at TT_MM_DESC_ADDR.
struct TtMmDesc {
    uint32_t go;
    uint32_t done;
    uint32_t cycles;
    uint32_t starved;
    uint32_t iters;
    uint32_t write_output;

    uint32_t row;
    uint32_t col;
    uint32_t rows;
    uint32_t cols;
    uint32_t self;
    uint32_t a_sender;
    uint32_t w_sender;
    uint32_t a_rects[4];
    uint32_t w_rect;
    uint32_t cast_reserve;

    uint32_t m_blocks;
    uint32_t n_blocks;
    uint32_t k_faces;
    uint32_t step_faces;
    uint32_t m_first;
    uint32_t m_count;
    uint32_t n_first;
    uint32_t n_count;
    uint32_t mb;
    uint32_t nb;
    uint32_t m_macros;
    uint32_t n_macros;

    uint32_t w_format;
    uint32_t phases;
    uint32_t w_block_bytes;

    uint32_t a_slots;
    uint32_t w_slots;
    uint32_t partials;
    uint32_t stages;

    uint32_t a_dram_base;
    uint32_t w_dram_base;
    uint32_t o_dram_base;
    uint32_t dram_noc0[TT_MM_DRAM_CHANNELS];
    uint32_t dram_noc1[TT_MM_DRAM_CHANNELS];
    uint32_t out_mode; // 0 = bench-mm (out_idx%8), 1 = row-striped (gm%8), 2 = 4-shard row-striped (gm%8 for RS)
};
static_assert(sizeof(TtMmDesc) <= 0x1000u);

static inline uint32_t mm_k_steps(const TtMmDesc &mm) {
    return mm.k_faces / mm.step_faces;
}

static inline uint32_t mm_split_first(uint32_t total, uint32_t parts, uint32_t part) {
    return (total * part) / parts;
}

struct MmStep {
    uint32_t m0, mc, n0, nc, ks;
    bool last;
};

static inline MmStep mm_step_info(const TtMmDesc &mm, uint32_t t) {
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t macro = t / k_steps;
    const uint32_t mi = macro / mm.n_macros;
    const uint32_t n0 = (macro % mm.n_macros) * mm.nb;
    const uint32_t m0 = mm_split_first(mm.m_count, mm.m_macros, mi);
    const uint32_t mc = mm_split_first(mm.m_count, mm.m_macros, mi + 1u) - m0;
    const uint32_t n_left = mm.n_count > n0 ? mm.n_count - n0 : 0u;
    const uint32_t nc = n_left < mm.nb ? n_left : mm.nb;
    const uint32_t ks = t % k_steps;
    return {m0, mc, n0, nc, ks, ks + 1u == k_steps};
}

static inline uint32_t mm_tag(uint32_t seq, uint32_t count) {
    return ((seq & 0xFFFu) << 20) | count;
}

static inline bool mm_reached(uint32_t word, uint32_t seq, uint32_t count) {
    return (word >> 20) == (seq & 0xFFFu) && (word & 0xFFFFFu) >= count;
}

static inline uint32_t mm_w_block_bytes(uint32_t w_format, uint32_t step_faces) {
    if (w_format == TT_MM_FMT_BFP4) {
        return step_faces * 576u;
    }
    if (w_format == TT_MM_FMT_BFP8) {
        return step_faces * 1088u;
    }
    return step_faces * TT_MM_FACE_BYTES;
}
