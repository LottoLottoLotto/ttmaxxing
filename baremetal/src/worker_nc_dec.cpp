// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Co-resident 4-RISC lockstep workers (NCRISC + TRISC0/1/2) for NemoChonk-Nano overlay_decode.
// Supports arbitrary M in [1..32] (B1R1..B8R4), arbitrary K multiple of 64, BFP8 & BFP4 weights,
// exact FP32 Dst accumulation and FP32 packing into OUT_RING.
#include <stdint.h>

#include "ckernel_ops.h"
#include "fw.h"
#include "nc_fw_common.h"

#ifndef NC_WORKER_RISC
#error "Compile with -DNC_WORKER_RISC=1|2|3|4"
#endif

#if NC_WORKER_RISC != NC_RISC_NCRISC
#define NC_TRISC_IDX (NC_WORKER_RISC - 2)
#include "nc_dsa_trisc.h"
#include "nc_gdp_trisc.h"
#include "nc_vec_trisc.h"
#include "nc_dec_v2_trisc.h"
#endif

namespace {

static inline volatile NcDecMailbox &mb() {
    return *(volatile NcDecMailbox *)NC_DEC_MB_ADDR;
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

#if NC_WORKER_RISC != NC_RISC_NCRISC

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
#if NC_WORKER_RISC == NC_RISC_TRISC0
    TTI_SETADCXY(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(1u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXY(2u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(2u, 0u, 0u, 0u, 0u, 15u);
#elif NC_WORKER_RISC == NC_RISC_TRISC1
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
#elif NC_WORKER_RISC == NC_RISC_TRISC2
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

#if NC_WORKER_RISC == NC_RISC_NCRISC

constexpr uint32_t kNoc1 = 0xFFB30000u;
constexpr uint32_t kNoc1WrAck = kNoc1 + 0x204u;
constexpr uint32_t kNocOutIdBase = 0x240u;

static inline bool noc1_id_idle(uint32_t id) {
    return (PHYS_RD32(kNoc1 + kNocOutIdBase + id * 4u) & 0xFFu) == 0u;
}

static inline void noc1_write_async(uint32_t dst_coord, uint32_t dst_addr, uint32_t src_l1, uint32_t bytes,
                                    uint32_t id, uint32_t vc) {
    const uint32_t base = kNoc1 + 2u * NOC_CMD_BUF_OFFSET;
    const uint32_t self_coord = PHYS_RD32(kNoc1 + NOC_ID_LOGICAL) & 0xFFFu;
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

static void run_ncrisc() {
    volatile NcDecMailbox &m = mb();
    const uint32_t om = m.out_mode;
    if (om == 0u) {
        return; // BRISC consumes OUT_RING directly!
    }
    const uint32_t total = m.num_strips;
    const uint32_t m_rows = m.m_rows;
    const uint32_t rg = m.row_groups;
    const uint32_t out_bytes = (m_rows == 1u) ? 64u : (rg * 512u);
    const uint32_t dst_base = m.dst_dram_base;
    const uint32_t dst_stride = m.dst_dram_stride;
    const uint32_t vc = m.vc & 3u;
    const uint32_t rot = m.rot;
    const bool split_t64 = (om == 4u);
    const bool do_top64 = (om == 2u || om == 3u || split_t64);
    const bool write_dram = (om == 1u || om == 2u);
    const bool write_gdp_l1 = (om == 5u);
    const uint32_t gdp_bytes = m_rows * 32u;
    const uint32_t vocab_base = m.chip_vocab_base;
    const uint32_t gmask_bits = m.gmask_row_bits;
    const uint32_t mr_end = split_t64 ? (m_rows >> 1) : m_rows;
    const bool use_ldm = do_top64 && (mr_end <= 4u) && (total >= 4u);

    // 1-cycle LDM stack min-heaps (2,048 B total <= 8 KiB NCRISC LDM) for split_t64 (m_rows <= 9) and B=1..4 Top-64!
    // Keeps every strip's heap sift/scan in 1-cycle LDM instead of L1, flushing once to heap_base after the loop.
    uint32_t ldm_ord[4][64];
    uint32_t ldm_idx[4][64];

    // Initialize per-row 64-element integer-key min-heaps in NC_DEC_SCRATCH_ADDR when falling back to L1 with total < 4
    auto *heap_base = (uint32_t *)NC_DEC_SCRATCH_ADDR;
    if (do_top64 && total < 4u) {
        for (uint32_t mr = 0u; mr < mr_end; ++mr) {
            uint32_t *h_ord = heap_base + mr * 128u;
            uint32_t *h_idx = h_ord + 64u;
            for (uint32_t i = 0u; i < 64u; ++i) {
                h_ord[i] = 0u;
                h_idx[i] = 0xFFFFFFFFu;
            }
        }
    }

    uint32_t issued = 0u;
    uint32_t done = 0u;
    uint32_t wr_issued = PHYS_RD32(kNoc1WrAck);
    uint32_t slot_wr_target[NC_DEC2_OUT_RING_SLOTS]{};
    const bool gdp_lf_qkv = (write_gdp_l1 && m.strip_id_base == 0xFFFFFFFFu);
    while (done < total) {
        while (issued < total && (issued - done) < 3u && m.out_ready > issued) {
            const uint32_t slot = issued & (NC_DEC2_OUT_RING_SLOTS - 1u);
            const uint32_t global_s = gdp_lf_qkv ? m.strip_dst_idx[issued] : (m.strip_id_base + issued * m.num_cores);
            const uint32_t slot_l1 = NC_DEC2_OUT_RING_ADDR + slot * NC_DEC2_OUT_RING_STRIDE;
            if (write_dram) {
                const uint32_t ch = (global_s + rot) & 7u;
                const uint32_t ch_slot = global_s >> 3;
                noc1_write_async(m.dram_noc1[ch], dst_base + ch_slot * dst_stride, slot_l1, out_bytes, 10u + slot, vc);
                slot_wr_target[slot] = ++wr_issued;
            } else if (write_gdp_l1) {
                const auto &cfg = *(const volatile NcDecCfg *)NC_DEC_CFG_ADDR;
                uint32_t dst_rank = 0u;
                uint32_t dst_addr = 0u;
                uint32_t sub_idx = 0u;
                if (global_s < 264u) {
                    dst_rank = 1u + (global_s >> 2);
                    sub_idx = global_s & 3u;
                    dst_addr = dst_base + sub_idx * 1024u;
                } else {
                    const uint32_t gs = global_s - 264u;
                    dst_rank = 67u + (gs >> 2);
                    sub_idx = gs & 3u;
                    dst_addr = dst_base + 0x1000u + sub_idx * 1024u;
                }
                const uint32_t flag_addr = NC_DEC_SCALAR_ADDR + 0x8F0u + sub_idx * 16u;
                if (dst_rank == m.core_rank) {
                    const auto *s32 = (const uint32_t *)slot_l1;
                    auto *d32 = (uint32_t *)dst_addr;
                    for (uint32_t k = 0u; k < (gdp_bytes >> 2); ++k) {
                        d32[k] = s32[k];
                    }
                    FENCE();
                    if (gdp_lf_qkv) {
                        *(volatile uint32_t *)flag_addr = *(const volatile uint32_t *)(NC_DEC_SCALAR_ADDR + 0x700u);
                        FENCE();
                    }
                    slot_wr_target[slot] = wr_issued;
                } else {
                    noc1_write_async(cfg.all_coords[dst_rank], dst_addr, slot_l1, gdp_bytes, 10u + slot, vc);
                    ++wr_issued;
                    if (gdp_lf_qkv) {
                        noc1_write_async(cfg.all_coords[dst_rank], flag_addr, NC_DEC_SCALAR_ADDR + 0x700u, 4u,
                                         10u + slot, vc);
                        ++wr_issued;
                    }
                    slot_wr_target[slot] = wr_issued;
                }
            }
            if (do_top64) {
                const auto *sp = (const uint32_t *)slot_l1;
                const uint32_t v0 = vocab_base + (global_s << 4);
                auto row_mask16 = [&](uint32_t mr) -> uint16_t {
                    return (((gmask_bits >> mr) & 1u) != 0u)
                               ? ((const uint16_t *)(NC_DEC_Y_L1_ADDR + mr * 8192u))[global_s]
                               : 0xFFFFu;
                };
                if (use_ldm) {
                    if (issued < 4u) {
                        const uint32_t base_i = issued << 4;
                        if (mr_end == 1u) {
                            uint32_t *h_ord = ldm_ord[0];
                            uint32_t *h_idx = ldm_idx[0];
                            const uint16_t m16 = row_mask16(0u);
                            for (uint32_t i = 0u; i < 16u; ++i) {
                                const uint32_t bits = (((m16 >> i) & 1u) != 0u) ? sp[i] : 0xFF800000u;
                                h_ord[base_i + i] = nc_math::f32_bits_to_ord(bits);
                                h_idx[base_i + i] = v0 + i;
                            }
                            if (issued == 3u) {
                                nc_math::top64_heapify_64(h_ord, h_idx);
                            }
                        } else {
                            for (uint32_t mr = 0u; mr < mr_end; ++mr) {
                                const uint32_t *row_p = sp + mr * 16u;
                                uint32_t *h_ord = ldm_ord[mr];
                                uint32_t *h_idx = ldm_idx[mr];
                                const uint16_t m16 = row_mask16(mr);
                                for (uint32_t i = 0u; i < 16u; ++i) {
                                    const uint32_t bits = (((m16 >> i) & 1u) != 0u) ? row_p[i] : 0xFF800000u;
                                    h_ord[base_i + i] = nc_math::f32_bits_to_ord(bits);
                                    h_idx[base_i + i] = v0 + i;
                                }
                                if (issued == 3u) {
                                    nc_math::top64_heapify_64(h_ord, h_idx);
                                }
                            }
                        }
                    } else if (mr_end == 1u) {
                        nc_math::top64_scan16_masked(ldm_ord[0], ldm_idx[0], sp, v0, row_mask16(0u));
                    } else {
                        for (uint32_t mr = 0u; mr < mr_end; ++mr) {
                            nc_math::top64_scan16_masked(ldm_ord[mr], ldm_idx[mr], sp + mr * 16u, v0, row_mask16(mr));
                        }
                    }
                } else if (issued < 4u && total >= 4u) {
                    const uint32_t base_i = issued << 4;
                    if (mr_end == 1u) {
                        uint32_t *h_ord = heap_base;
                        uint32_t *h_idx = heap_base + 64u;
                        const uint16_t m16 = row_mask16(0u);
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const uint32_t bits = (((m16 >> i) & 1u) != 0u) ? sp[i] : 0xFF800000u;
                            h_ord[base_i + i] = nc_math::f32_bits_to_ord(bits);
                            h_idx[base_i + i] = v0 + i;
                        }
                        if (issued == 3u) {
                            nc_math::top64_heapify_64(h_ord, h_idx);
                        }
                    } else {
                        for (uint32_t mr = 0u; mr < mr_end; ++mr) {
                            const uint32_t *row_p = sp + mr * 16u;
                            uint32_t *h_ord = heap_base + mr * 128u;
                            uint32_t *h_idx = h_ord + 64u;
                            const uint16_t m16 = row_mask16(mr);
                            for (uint32_t i = 0u; i < 16u; ++i) {
                                const uint32_t bits = (((m16 >> i) & 1u) != 0u) ? row_p[i] : 0xFF800000u;
                                h_ord[base_i + i] = nc_math::f32_bits_to_ord(bits);
                                h_idx[base_i + i] = v0 + i;
                            }
                            if (issued == 3u) {
                                nc_math::top64_heapify_64(h_ord, h_idx);
                            }
                        }
                    }
                } else if (mr_end == 1u) {
                    nc_math::top64_scan16_masked(heap_base, heap_base + 64u, sp, v0, row_mask16(0u));
                } else {
                    for (uint32_t mr = 0u; mr < mr_end; ++mr) {
                        uint32_t *h_ord = heap_base + mr * 128u;
                        nc_math::top64_scan16_masked(h_ord, h_ord + 64u, sp + mr * 16u, v0, row_mask16(mr));
                    }
                }
            }
            ++issued;
            if (split_t64) {
                done = issued;
                m.top64_nc_done = done;
                FENCE();
            } else if (!write_dram && !write_gdp_l1) {
                done = issued;
                m.out_free = done;
                FENCE();
            }
        }
        if (write_dram || write_gdp_l1) {
            while (done < issued) {
                const uint32_t dslot = done & (NC_DEC2_OUT_RING_SLOTS - 1u);
                if ((int32_t)(PHYS_RD32(kNoc1WrAck) - slot_wr_target[dslot]) < 0 || !noc1_id_idle(10u + dslot)) {
                    break;
                }
                ++done;
                m.out_free = done;
                FENCE();
            }
        }
    }
    if (do_top64) {
        if (use_ldm) {
            // For m_rows == 1: sort directly in LDM via Quicksort and copy ONCE to L1 heap_base!
            // For m_rows > 1: copy rows [0..mr_end-1] ONCE to L1 heap_base for 5-RISC NC_WCMD_SORT_TOP64.
            if (m_rows == 1u) {
                nc_math::top64_quicksort_64_desc(ldm_ord[0], ldm_idx[0]);
            }
            for (uint32_t mr = 0u; mr < mr_end; ++mr) {
                uint32_t *dst_o = heap_base + mr * 128u;
                uint32_t *dst_i = dst_o + 64u;
                const uint32_t *src_o = ldm_ord[mr];
                const uint32_t *src_i = ldm_idx[mr];
                for (uint32_t i = 0u; i < 64u; i += 4u) {
                    dst_o[i + 0u] = src_o[i + 0u];
                    dst_o[i + 1u] = src_o[i + 1u];
                    dst_o[i + 2u] = src_o[i + 2u];
                    dst_o[i + 3u] = src_o[i + 3u];
                    dst_i[i + 0u] = src_i[i + 0u];
                    dst_i[i + 1u] = src_i[i + 1u];
                    dst_i[i + 2u] = src_i[i + 2u];
                    dst_i[i + 3u] = src_i[i + 3u];
                }
            }
        } else if (m_rows == 1u) {
            nc_math::top64_sort_row_ldm(heap_base, heap_base + 64u);
        }
        FENCE();
    }
}

#elif NC_WORKER_RISC == NC_RISC_TRISC0

static void run_trisc0() {
    volatile NcDecMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t k_tiles = m.k_tiles;
    const uint32_t tile_bytes = (m.wfmt == NC_WFMT_BFP4) ? 144u : 272u;
    const bool row1 = (m.m_rows == 1u);
    const uint32_t rg = m.row_groups;
    const uint32_t x_grp_b = m.x_grp_bytes;
    const uint32_t x_k_off = m.k_start * (row1 ? 32u : 256u);
    const bool fuse_sh = (m.act_mode == 4u);
    const uint32_t x_base_ovr = *(const volatile uint32_t *)NC_DEC2_X_BASE_ADDR;
    const uint32_t x_base = (x_base_ovr != 0u) ? x_base_ovr : NC_DEC_X_ACT_ADDR;

    if (fuse_sh) {
        tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
        tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
        tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_BLK_FREE));
        tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_P_PACKED));
        TTI_ZEROSRC(0u, 0u, 1u, 3u);
        nc_vec_trisc::unpack0_cfg_bf16_srca();
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        m.sem_init_done = m.go;
        FENCE();
        nc_vec_trisc::unpack0_bf16_rows(m.x_l1_base, total * rg * 8u);
        tensix_instruction(TT_OP_SEMWAIT(STALL_UNPACK | STALL_CFG | STALL_THCON | STALL_SYNC, NC_SEM_BLK_FREE, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_BLK_FREE));
        const uint32_t wdf = (m.wfmt == NC_WFMT_BFP4) ? uint32_t(DataFormat::BFP4) : uint32_t(DataFormat::BFP8);
        const uint32_t bf16 = uint32_t(DataFormat::BF16);
        const uint32_t fp32 = uint32_t(DataFormat::FP32);
        TTI_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_FPU);
        nc_vec_trisc::wrcfg_reg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
        nc_vec_trisc::wrcfg_reg(64u, (16u << 16) | 0x10u | wdf);
        nc_vec_trisc::wrcfg_reg(72u, wdf | (1u << 8));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    }

    TTI_SETC16(5u, 4u);
    TTI_SETADCXY(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCZW(3u, 0u, 0u, 0u, 0u, 15u);
    TTI_SETADCXX(1u, 1023u, 0u);
    tensix_instruction(TT_OP_SETADCXX(2u, row1 ? 63u : 511u, 0u));
    TTI_ZEROSRC(0u, 0u, 1u, 3u);
    if (!fuse_sh) {
        tensix_instruction(TT_OP_SEMINIT(15u, 2u, NC_SEM_EMPTY));
        tensix_instruction(TT_OP_SEMINIT(15u, 0u, NC_SEM_FILLED));
    }
    if (rg == 1u) {
        set_base_pipelined(L1Base::Unpack1, x_base + x_k_off);
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    }
    wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
    if (fuse_sh) {
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_P_PACKED));
    } else {
        m.sem_init_done = m.go;
        FENCE();
    }

    const uint32_t w_mask = nc_dec2_w_ring_slots(k_tiles, m.wfmt) - 1u;
    const uint32_t w_stride = nc_dec2_w_ring_stride(k_tiles, m.wfmt);
    for (uint32_t s = 0u; s < total; ++s) {
        while (m.w_ready <= s) {
            FENCE();
        }
        const uint32_t slot = s & w_mask;
        const uint32_t w_addr = NC_DEC2_W_RING_ADDR + slot * w_stride;

        for (uint32_t g = 0u; g < rg; ++g) {
            if (rg > 1u) {
                tensix_instruction(TT_OP_STALLWAIT(1u | STALL_CFG | STALL_THCON, WAIT_UNPACK0 | WAIT_UNPACK1));
                set_base_pipelined(L1Base::Unpack1, x_base + g * x_grp_b + x_k_off);
                TTI_NOP;
                TTI_NOP;
                TTI_NOP;
            }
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
        }
        wait_tensix(WAIT_UNPACK0 | WAIT_UNPACK1);
        m.w_free = s + 1u;
        FENCE();
    }
}

#elif NC_WORKER_RISC == NC_RISC_TRISC1

static void run_trisc1() {
    volatile NcDecMailbox &m = mb();
    const uint32_t total = m.num_strips * m.row_groups;
    const uint32_t k_tiles = m.k_tiles;
    const bool row1 = (m.m_rows == 1u);
    const bool lofi = (m.wfmt == NC_WFMT_BFP4);
    const uint32_t bc = row1 ? 1u : 0u;
    const uint32_t n_ph = lofi ? 1u : 2u;
    const uint32_t rep_len = n_ph * 4u;
    const uint32_t quads = k_tiles >> 2;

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
    const uint32_t act_mode = m.act_mode;
    const uint32_t rg = m.row_groups;
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    if (act_mode == 1u) {
        nc_vec_trisc::sfpu_init_exp_consts();
    } else if (act_mode == 2u) {
        if (row1) {
            nc_vec_trisc::sfpu_load_imm32(5u, nc_math::f2u(m.row_scale[0]));
        } else {
            const uint32_t mr = m.m_rows;
            for (uint32_t gi = 0u; gi < rg; ++gi) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t idx = gi * 8u + k;
                    const float sv = (idx < mr) ? m.row_scale[idx] : 0.0f;
                    nc_vec_trisc::sfpu_load_imm32(k, nc_math::f2u(sv));
                }
                TTI_SFPTRANSP(0u, 0u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, 256u + gi * 8u));
                tensix_instruction(TT_OP_SFPSTORE(4u, 3u, 0u, 256u + gi * 8u + 4u));
            }
        }
    }
    wait_tensix(WAIT_FPU | WAIT_SFPU);

    uint32_t half = 0u;
    uint32_t g = 0u;
    const uint32_t lim = row1 ? 4u : 8u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    if (act_mode == 4u) {
        TTI_SETC16(14u, 0x0000u);
        nc_vec_trisc::mova2d_chunks(total * 8u, 256u);
        TTI_STALLWAIT(STALL_SYNC, WAIT_FPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_BLK_FREE));
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SFPU | STALL_SYNC, NC_SEM_P_PACKED, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_P_PACKED));
        TTI_SETRWC(0u, 0u, 0u, 0u, 0u, 15u);
    }
    tensix_instruction(TT_OP_SETC16(14u, row1 ? 0x0110u : 0x0810u));
    for (uint32_t pass = 0u; pass < total; ++pass) {
        const uint32_t db = half ? 64u : 0u;
        const uint32_t zb = half ? 4u : 0u;
        const uint32_t rep_slot = half ? 8u : 0u;
        tensix_instruction(TT_OP_SEMWAIT(STALL_MATH | STALL_SYNC, NC_SEM_EMPTY, 1u));
        tensix_instruction(TT_OP_SEMGET(NC_SEM_EMPTY));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb));
        tensix_instruction(TT_OP_ZEROACC(1u, 1u, 0u, 0u, zb + 1u));
        for (uint32_t q = 0u; q < quads; ++q) {
            tensix_instruction(TT_OP_REPLAY(rep_slot, rep_len, 0u, 0u));
        }
        TTI_STALLWAIT(STALL_SFPU, WAIT_FPU);
        if (act_mode == 0u) {
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        } else if (act_mode == 1u) {
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u); // match nn.Linear BF16 output & prefill run_gemm64
                nc_vec_trisc::sfpu_clamped_relu2_l0(false);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        } else if (act_mode == 2u) {
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                if (!row1 && (eo == 0u || eo == 4u)) {
                    tensix_instruction(TT_OP_SFPLOAD(5u, 3u, 0u, 256u + g * 8u + eo));
                }
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFPMUL(0u, 5u, 9u, 0u, 0u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        } else if (act_mode == 4u) {
            const uint32_t sh_db = 256u + pass * 8u;
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, sh_db + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        } else {
            for (uint32_t eo = 0u; eo < lim; eo += 2u) {
                tensix_instruction(TT_OP_SFPLOAD(0u, 3u, 0u, db + eo));
                tensix_instruction(TT_OP_SFPLOAD(2u, 3u, 0u, db + 8u + eo));
                TTI_SFPADD(10u, 0u, 2u, 0u, 0u);
                TTI_SFP_STOCH_RND(0u, 0u, 0u, 0u, 0u, 1u);
                tensix_instruction(TT_OP_SFPSTORE(0u, 3u, 0u, db + eo));
            }
        }
        TTI_STALLWAIT(STALL_SYNC, WAIT_SFPU);
        tensix_instruction(TT_OP_SEMPOST(NC_SEM_FILLED));
        half ^= 1u;
        if (++g == rg) {
            g = 0u;
        }
    }
    TTI_SFPENCC(0u, 0u, 0u, 10u);
    wait_tensix(WAIT_FPU | WAIT_SFPU);
}

#elif NC_WORKER_RISC == NC_RISC_TRISC2

static void run_trisc2() {
    volatile NcDecMailbox &m = mb();
    const uint32_t total = m.num_strips;
    const uint32_t rg = m.row_groups;
    const bool row1 = (m.m_rows == 1u);
    const uint32_t act_mode = m.act_mode;
    const bool bf16_out = (act_mode == 1u || act_mode == 3u || act_mode == 4u);
    const uint32_t g_stride = bf16_out ? 256u : 512u;

    if (bf16_out) {
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_dma_reg(0x051u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 70u));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    }

    uint32_t half = 0u;
    while (m.sem_init_done != m.go) {
        FENCE();
    }
    for (uint32_t s = 0u; s < total; ++s) {
        while (s >= NC_DEC2_OUT_RING_SLOTS && m.out_free <= (s - NC_DEC2_OUT_RING_SLOTS)) {
            FENCE();
        }
        const uint32_t slot = s & (NC_DEC2_OUT_RING_SLOTS - 1u);
        const uint32_t out_base = NC_DEC2_OUT_RING_ADDR + slot * NC_DEC2_OUT_RING_STRIDE;

        for (uint32_t g = 0u; g < rg; ++g) {
            tensix_instruction(TT_OP_SEMWAIT(STALL_PACK | STALL_THCON | STALL_CFG | STALL_SYNC, NC_SEM_FILLED, 1u));
            tensix_instruction(TT_OP_SEMGET(NC_SEM_FILLED));
            tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
            set_base_pipelined(L1Base::Pack, out_base + g * g_stride);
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
            tensix_instruction(TT_OP_SEMPOST(NC_SEM_EMPTY));
            half ^= 1u;
        }
        m.out_ready = s + 1u;
        FENCE();
    }
    if (bf16_out) {
        tensix_instruction(TT_OP_STALLWAIT(STALL_CFG | STALL_THCON, WAIT_PACK));
        set_dma_reg(0x001u);
        tensix_instruction(TT_OP_WRCFG(0u, 0u, 70u));
        TTI_NOP;
        TTI_NOP;
        TTI_NOP;
    }
    wait_tensix(WAIT_PACK);
}

#endif

} // namespace

extern "C" [[gnu::optimize("Os")]] void worker_5r_main() {
    disable_dcache_and_sg();
#if NC_WORKER_RISC != NC_RISC_NCRISC
    thread_setup();
#endif
    volatile NcDecMailbox &m = mb();
    m.heartbeat[NC_WORKER_RISC] = 1u;
    FENCE();

    uint32_t seen = 0u;
    for (;;) {
        FENCE();
        const uint32_t go = m.go;
        if (go == seen) {
            continue;
        }
        seen = go;
        if (m.cmd == NC_WCMD_STOP) {
            m.done[NC_WORKER_RISC] = go;
            FENCE();
            for (;;) {
            }
        }
        if (m.cmd == NC_WCMD_MVMUL) {
#if NC_WORKER_RISC == NC_RISC_NCRISC
            run_ncrisc();
#elif NC_WORKER_RISC == NC_RISC_TRISC0
            run_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            run_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            run_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_DSA_IDX) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dsa_trisc::run_dsa_idx_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dsa_trisc::run_dsa_idx_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dsa_trisc::run_dsa_idx_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_DSA_MQA) {
#if NC_WORKER_RISC == NC_RISC_NCRISC
            volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
            if ((d.normalize_bf16 & 8u) != 0u) {
                const uint32_t op_seq = d.op;
                while (d.pack_done != op_seq) {
                    FENCE();
                }
                FENCE();
                nc_dsa_util::unpack_mqa_out_to_part_slice((const uint32_t *)d.out_l1, (uint32_t *)d.part_l1,
                                                          d.part_rows, d.n_grp, 0u, 4u);
            }
#elif NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dsa_trisc::run_dsa_mqa_trisc0();
            {
                volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
                if ((d.normalize_bf16 & 8u) != 0u) {
                    const uint32_t op_seq = d.op;
                    while (d.pack_done != op_seq) {
                        FENCE();
                    }
                    FENCE();
                    nc_dsa_util::unpack_mqa_out_to_part_slice((const uint32_t *)d.out_l1, (uint32_t *)d.part_l1,
                                                              d.part_rows, d.n_grp, 1u, 4u);
                }
            }
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dsa_trisc::run_dsa_mqa_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dsa_trisc::run_dsa_mqa_trisc2();
            {
                volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
                if ((d.normalize_bf16 & 8u) != 0u) {
                    nc_dsa_util::unpack_mqa_out_to_part_slice((const uint32_t *)d.out_l1, (uint32_t *)d.part_l1,
                                                              d.part_rows, d.n_grp, 2u, 4u);
                }
            }
#endif
        } else if (m.cmd == NC_WCMD_DSA_LN_WPROJ) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dsa_trisc::run_dsa_ln_wproj_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dsa_trisc::run_dsa_ln_wproj_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dsa_trisc::run_dsa_ln_wproj_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_GDP_DB) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_gdp_trisc::run_gdp_db_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_gdp_trisc::run_gdp_db_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_gdp_trisc::run_gdp_db_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_GDP_CONV) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_gdp_trisc::run_gdp_conv_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_gdp_trisc::run_gdp_conv_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_gdp_trisc::run_gdp_conv_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_GDP_QKNORM) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_gdp_trisc::run_gdp_qknorm_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_gdp_trisc::run_gdp_qknorm_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_gdp_trisc::run_gdp_qknorm_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_GDP_SSM) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_gdp_trisc::run_gdp_ssm_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_gdp_trisc::run_gdp_ssm_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_gdp_trisc::run_gdp_ssm_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_GDP_ONORM) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_gdp_trisc::run_gdp_onorm_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_gdp_trisc::run_gdp_onorm_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_gdp_trisc::run_gdp_onorm_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_SFPU_WIDE_READ) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_vec_trisc::run_vec_wide_read_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_vec_trisc::run_vec_wide_read_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_vec_trisc::run_vec_wide_read_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_SFPU_WIDE_WRITE) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_vec_trisc::run_vec_wide_write_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_vec_trisc::run_vec_wide_write_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_vec_trisc::run_vec_wide_write_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_SFPU_RELU2_BLK) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_vec_trisc::run_vec_relu2_blk_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_vec_trisc::run_vec_relu2_blk_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_vec_trisc::run_vec_relu2_blk_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_SFPU_MOE_ROUTER) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_vec_trisc::run_vec_moe_router_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_vec_trisc::run_vec_moe_router_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_vec_trisc::run_vec_moe_router_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_SFPU_REDUCE_NORM) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_vec_trisc::run_vec_reduce_norm_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_vec_trisc::run_vec_reduce_norm_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_vec_trisc::run_vec_reduce_norm_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_MOE_RED40) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_moe_red40_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_moe_red40_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dec_v2_trisc::run_moe_red40_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_SFPU_AR_SUM) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_vec_trisc::run_vec_ar_sum_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_vec_trisc::run_vec_ar_sum_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_vec_trisc::run_vec_ar_sum_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_TILE_X) {
            if (m.act_mode == 2u) {
                nc_math::tile_x_slice_5r_indexed((const uint16_t *)m.x_l1_base, (const uint16_t *)m.dst_dram_base,
                                                 (uint16_t *)NC_DEC_X_ACT_ADDR, m.m_rows, m.k_tiles, m.row_groups,
                                                 uint32_t(NC_WORKER_RISC - 1u), 5u);
            } else if (m.act_mode != 0u) {
                nc_math::tile_x_slice_5r_nozero((const uint16_t *)m.x_l1_base, (uint16_t *)NC_DEC_X_ACT_ADDR, m.m_rows,
                                                m.k_tiles, m.row_groups, uint32_t(NC_WORKER_RISC - 1u), 5u);
            } else {
                nc_math::tile_x_slice_5r((const uint16_t *)m.x_l1_base, (uint16_t *)NC_DEC_X_ACT_ADDR, m.m_rows,
                                         m.k_tiles, m.row_groups, uint32_t(NC_WORKER_RISC - 1u), 5u);
            }
        } else if (m.cmd == NC_WCMD_SORT_TOP64) {
            auto *heap_base = (uint32_t *)NC_DEC_SCRATCH_ADDR;
            for (uint32_t mr = uint32_t(NC_WORKER_RISC - 1u); mr < m.m_rows; mr += 5u) {
                uint32_t *so = heap_base + mr * 128u;
                nc_math::top64_sort_row_ldm(so, so + 64u);
            }
        } else if (m.cmd == NC_WCMD_QSELECT) {
            const auto &qd = *(const nc_dsa_util::NcQselectDesc *)NC_DEC_QSEL_DESC_ADDR;
            auto *all_ords = (uint32_t *)qd.scratch_l1 + uint32_t(NC_WORKER_RISC - 1u) * qd.scratch_stride_u32;
            nc_dsa_util::resolve_exact_cand_slice_o2((const uint8_t *)qd.y_base_l1, qd.cand_stride, qd.dyn_slot_b,
                                                     qd.num_chips, qd.chip_rank, qd.active_mask, all_ords,
                                                     (nc_dsa_util::NcDsaRadTok *)qd.rad_l1,
                                                     uint32_t(NC_WORKER_RISC - 1u), 5u, qd.use_bin256 != 0u);
        } else if (m.cmd == NC_WCMD_REPACK_TAIL_BF16) {
            nc_dsa_util::repack_bf16_kv_slice((const uint16_t *)m.x_l1_base, (uint16_t *)m.dst_dram_base, m.m_rows,
                                              uint32_t(NC_WORKER_RISC - 1u), 5u);
        } else if (m.cmd == NC_WCMD_DSA_HIST) {
            const auto &dd = *(const nc_dsa_util::NcDsa5RDesc *)NC_DEC_DSA5R_DESC_ADDR;
            nc_dsa_util::dsa_5r_hist_desc(dd, uint32_t(NC_WORKER_RISC));
        } else if (m.cmd == NC_WCMD_DSA_MASK) {
            const auto &dd = *(const nc_dsa_util::NcDsa5RDesc *)NC_DEC_DSA5R_DESC_ADDR;
            nc_dsa_util::dsa_5r_mask_desc(dd, uint32_t(NC_WORKER_RISC));
        } else if (m.cmd == NC_WCMD_DSA_IDX_V2) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_dsa_idx_v2_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_dsa_idx_v2_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dsa_trisc::run_dsa_idx_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_DSA_MQA_V2) {
#if NC_WORKER_RISC == NC_RISC_NCRISC
            volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
            if ((d.normalize_bf16 & 8u) != 0u) {
                const uint32_t op_seq = d.op;
                while (d.pack_done != op_seq) {
                    FENCE();
                }
                FENCE();
                nc_dsa_util::unpack_mqa_out_to_part_slice((const uint32_t *)d.out_l1, (uint32_t *)d.part_l1,
                                                          d.part_rows, d.n_grp, 0u, 4u);
            }
#elif NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_dsa_mqa_v2_trisc0();
            {
                volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
                if ((d.normalize_bf16 & 8u) != 0u) {
                    const uint32_t op_seq = d.op;
                    while (d.pack_done != op_seq) {
                        FENCE();
                    }
                    FENCE();
                    nc_dsa_util::unpack_mqa_out_to_part_slice((const uint32_t *)d.out_l1, (uint32_t *)d.part_l1,
                                                              d.part_rows, d.n_grp, 1u, 4u);
                }
            }
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_dsa_mqa_v2_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dec_v2_trisc::run_dsa_mqa_v2_trisc2();
            {
                volatile NcTensixOpDesc &d = *(volatile NcTensixOpDesc *)NC_TENSIX_OP_ADDR;
                if ((d.normalize_bf16 & 8u) != 0u) {
                    nc_dsa_util::unpack_mqa_out_to_part_slice((const uint32_t *)d.out_l1, (uint32_t *)d.part_l1,
                                                              d.part_rows, d.n_grp, 2u, 4u);
                }
            }
#endif
        } else if (m.cmd == NC_WCMD_DSA_TILE_Q) {
#if NC_WORKER_RISC != NC_RISC_TRISC1
            const auto &dd = *(const nc_dsa_util::NcDsa5RDesc *)NC_DEC_DSA5R_DESC_ADDR;
            constexpr uint32_t wid =
                (NC_WORKER_RISC == NC_RISC_NCRISC) ? 0u : ((NC_WORKER_RISC == NC_RISC_TRISC0) ? 1u : 2u);
            const uint32_t q_stride_u32 = (dd.mode >> 1) ? (dd.mode >> 1) : 8u;
            nc_dsa_util::tile_q_bf16_ptrs_slice(dd.lo, dd.ru, (dd.mode & 1u) != 0u, (uint16_t *)dd.out_l1, wid, 4u,
                                                q_stride_u32);
#endif
        } else if (m.cmd == NC_WCMD_GDP_CONV_V2) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_gdp_conv_v2_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_gdp_conv_v2_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dec_v2_trisc::run_gdp_conv_v2_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_GDP_DB_ACT) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_gdp_db_act_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_gdp_db_act_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dec_v2_trisc::run_gdp_db_act_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_GDP_SSM_V2) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_gdp_ssm_v2_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_gdp_ssm_v2_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dec_v2_trisc::run_gdp_ssm_v2_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_WIDE_WRITE_V2) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_wide_write_v2_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_wide_write_v2_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dec_v2_trisc::run_wide_write_v2_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_WIDE_READ_V2) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_wide_read_v2_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_wide_read_v2_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dec_v2_trisc::run_wide_read_v2_trisc2();
#endif
        } else if (m.cmd == NC_WCMD_MOE_P3_V2) {
#if NC_WORKER_RISC == NC_RISC_TRISC0
            nc_dec_v2_trisc::run_moe_p3_v2_trisc0();
#elif NC_WORKER_RISC == NC_RISC_TRISC1
            nc_dec_v2_trisc::run_moe_p3_v2_trisc1();
#elif NC_WORKER_RISC == NC_RISC_TRISC2
            nc_dec_v2_trisc::run_moe_p3_v2_trisc2();
#endif
        }
        FENCE();
        m.done[NC_WORKER_RISC] = go;
        FENCE();
    }
}
