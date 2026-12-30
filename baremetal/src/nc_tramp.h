// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Resident 4 KiB BRISC on-chip overlay trampoline at top of L1 [0x17F000 .. 0x180000).
// Stays permanently resident across overlay_decode (5-RISC lockstep), overlay_prefill (3-TRISC + BRISC 2D-mcast),
// and future Stage 6 overlay_vision. Loads all 5 RISCs in parallel across 8 GDDR6 channels, preserves ARC [0x10..0x20),
// supports up to 4 harvested column multicast rectangles, sets NCRISC/TRISC0..2 reset PCs, flushes all 5 I-caches,
// and barriers across all active cores in < 0.5 ms with ZERO host BRISC resets and ZERO ERISC1 resets.
#pragma once

#include <stddef.h>
#include <stdint.h>

#define NC_TRAMP_BASE 0x17F000u
#define NC_TRAMP_REENTER_ADDR 0x17F008u
#define NC_TRAMP_CODE_END 0x17FC00u
#define NC_TRAMP_MAILBOX_ADDR 0x17FC00u
#define NC_TRAMP_END 0x180000u
#define NC_TRAMP_MAGIC 0x4E435452u // "NCTR"

#define NC_TRAMP_OVL_IDLE 0u
#define NC_TRAMP_OVL_DECODE 1u
#define NC_TRAMP_OVL_PREFILL 2u
#define NC_TRAMP_OVL_VISION 3u
#define NC_TRAMP_OVL_DECODE_B1 4u

#define NC_TRAMP_FLAG_SAVE 1u

#define NC_TRAMP_MAX_SAVES 2u
#define NC_TRAMP_MAX_ZEROS 4u
#define NC_TRAMP_MAX_LOADS 8u

#define NC_TRAMP_PC_NONE 0xFFFFFFFFu
#define NC_TRAMP_ZERO_BUF_BYTES 0x10000u // 64 KiB DRAM zero buffer per channel

struct NcTrampSeg {
    uint32_t l1_addr;
    uint32_t dram_addr;
    uint32_t bytes;
    uint32_t tile_stride; // 0 = shared; >0 = per-tile in channel (tile_index & 7) at dram_addr + (tile_index >> 3) * stride
};
static_assert(sizeof(NcTrampSeg) == 16u);

struct NcTrampZero {
    uint32_t l1_addr;
    uint32_t bytes;
};
static_assert(sizeof(NcTrampZero) == 8u);

struct NcTrampBundle {
    uint32_t overlay_id;
    uint32_t entry_pc;
    uint32_t ncrisc_pc;
    uint32_t trisc_pc[3];
    uint32_t release_mask;
    uint32_t zero_dram_addr;
    uint32_t num_saves;
    uint32_t num_zeros;
    uint32_t num_loads;
    uint32_t pad0;
    NcTrampSeg saves[NC_TRAMP_MAX_SAVES];   // 32 B
    NcTrampZero zeros[NC_TRAMP_MAX_ZEROS];  // 32 B
    NcTrampSeg loads[NC_TRAMP_MAX_LOADS];   // 128 B
    uint32_t pad1[4];                       // 16 B -> total 256 B
};
static_assert(sizeof(NcTrampBundle) == 256u);

struct NcTrampCmd {
    uint32_t bundle_dram_addr;
    uint32_t target_overlay;
    uint32_t flags;
    uint32_t cmd_seq;
};
static_assert(sizeof(NcTrampCmd) == 16u);

struct NcTrampMailbox {
    // +0x000: static tile identity (written once by host at session open)
    uint32_t magic;
    uint32_t chip;
    uint32_t tile_index;
    uint32_t chip_tiles;
    uint32_t my_coord;
    uint32_t root_coord;
    uint32_t dram_coord;   // NoC 0 DRAM endpoint for bank = tile_index & 7
    uint32_t dram_noc1;    // NoC 1 DRAM endpoint for bank = tile_index & 7 (Hard Law #1 writes)
    uint32_t dram_bank;    // tile_index & 7
    uint32_t sim;          // 1 on ttsim, 0 on silicon
    uint32_t num_rects;    // 1..4 contiguous column multicast rectangles
    uint32_t grid_rects[4]; // pre-encoded NOC0 multicast rect encodings ((x0<<12)|(y0<<18)|x1|(y1<<6))
    uint32_t pad0;

    // +0x040: switch command written by host to tile 0, multicast by tile 0 to all tiles
    alignas(64) NcTrampCmd cmd;
    NcTrampCmd cmd_stage;
    uint32_t cmd_pad[8];

    // +0x080: status & telemetry
    alignas(64) uint32_t booted;
    uint32_t yield_seq;
    uint32_t active_overlay;
    uint32_t ack_seq;
    uint32_t switch_cycles;
    uint32_t total_switches;
    uint32_t seen_seq;
    uint32_t last_error;
    uint32_t status_pad[8];

    // +0x0C0: grid barrier state & atomic scratch
    alignas(64) uint32_t barrier_arrive;
    uint32_t barrier_pad0[3];
    alignas(16) uint32_t barrier_release[4];
    alignas(16) uint32_t at_ret[4];
    uint32_t barrier_seq;
    uint32_t barrier_count;
    uint32_t barrier_pad1[2];

    // +0x100: 256-byte staging buffer for DMA-loaded NcTrampBundle
    alignas(64) NcTrampBundle bundle;
};
static_assert(sizeof(NcTrampMailbox) <= NC_TRAMP_END - NC_TRAMP_MAILBOX_ADDR);
static_assert(offsetof(NcTrampMailbox, cmd) == 0x40u);
static_assert(offsetof(NcTrampMailbox, booted) == 0x80u);
static_assert(offsetof(NcTrampMailbox, barrier_arrive) == 0xC0u);
static_assert(offsetof(NcTrampMailbox, bundle) == 0x100u);
