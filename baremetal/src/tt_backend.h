// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

enum class TtFirmwareBackend {
    sim,
    silicon,
};

struct TtMeshConfig {
    static constexpr size_t max_chips = 4;
    static constexpr size_t tiles_per_chip = 8;
    size_t shard_count = 1;

    constexpr bool valid() const {
        return shard_count == 1 || shard_count == tiles_per_chip || shard_count == max_chips * tiles_per_chip;
    }
    constexpr size_t chip_count() const {
        return shard_count == max_chips * tiles_per_chip ? max_chips : 1;
    }
    constexpr size_t local_shard_count() const {
        return shard_count / chip_count();
    }
};

// Runs the firmware primitive checks (all, or the one named `only`) `repeat` times on fresh inputs.
// Prints one line per check and returns whether all matched the host proxy bit for bit.
bool run_tt_checks(TtFirmwareBackend backend, const char *sim_path, TtMeshConfig mesh, const char *only, size_t repeat);

// Probes active Ethernet links across silicon devices (TT_LAB_DEVICES or all present) and prints
// discovered 4-chip 2-link bidirectional Ethernet rings inside a single PCIe group.
bool run_qb2_eth_probe();

// Benchmarks and bit-verifies the 4-chip QB2 2-link bidirectional ERISC1 ring collectives
// for NemoChonk-Nano dim=3072 L1 decode sizes (B1R1..B8R4) and C=4096 8-channel striped DRAM AG/RS.
bool run_qb2_eth_bench(TtFirmwareBackend backend, const char *sim_path, size_t repeat);

// Benchmarks and verifies the 480-core 3-TRISC + BRISC 2D-multicast 64x64 matmul for NemoChonk-Nano shapes.
// Enforces Hard Law #7: caps P300 cards to 850 MHz via SMC HOST_FMAX (0x23) with 800 MHz KMD fallback
// (also honors TT_LAB_FORCE_FMAX_MHZ for explicit SMC cap testing on Galaxy).
bool run_qb2_mm_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t repeat);

// Benchmarks and verifies 5-RISC lockstep bulk DRAM streaming (NOC0 reads <8 in-flight, NOC1 static-VC writes <4
// in-flight) and unchunked K=3072 / K=768 BFP8/BFP4 MVMUL (R=1 and R=8) on 1 or 4 chips.
bool run_qb2_dram_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t repeat);

// Verifies the resident 0x17F000 BRISC on-chip overlay trampoline across 1 or 4 chips (all active cols,
// harvested multicast rects, ARC [0x10..0x1F] preservation, < 0.5 ms GDDR6 bundle load & switch latency).
bool run_qb2_tramp_bench(TtFirmwareBackend backend, const char *sim_path, size_t chips, size_t repeat);
