// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Unified Multi-Row (M = 1..32) MVMUL_MT engine for Inkling-2-Mini on 1x Blackhole P150.
// Included by brisc_ink_dec.cpp. Powers:
//   1. Chunked Prefill (M <= 32, causal_single_seq=1)
//   2. MTP Block-8 Speculative Verify (M = 8, causal_single_seq=1)
//   3. High-Concurrency Batched Decode (B = 1..32 concurrent slots, causal_single_seq=0)
#pragma once

namespace {

// Multi-Tile 4-strip x (rg*8)-row GEMM (rg=1..4, up to 32 rows, single-pass for arbitrary k_tiles up to 256!).
// Input X at x_act_addr: compact BF16 [total_k_tiles][rg*8][16] (stride rg*256 B/tile).
// Output Y at out_base_l1: [n_strips][rg*8][16] FP32 (stride rg*512 B/strip).
[[gnu::noinline]] static void run_mvmul_mt_list(uint32_t src_coord, const uint32_t *dram_addrs, uint32_t n_strips,
                                                uint32_t total_k_tiles, uint32_t wfmt, uint32_t rg,
                                                uint32_t x_act_addr = INK_X_ACT_ADDR,
                                                uint32_t out_base_l1 = INK_LOCAL_OUT_ADDR,
                                                uint32_t x_act_addr2 = 0u,
                                                uint32_t x_pass_n = 0u,
                                                const uint32_t *x_pass_addrs = nullptr,
                                                uint32_t w_ring_base = INK_W_RING_ADDR,
                                                uint32_t w_ring_cap = 0u,
                                                uint32_t x_blk_sz = 0u) {
    if (n_strips == 0u) return;
    const volatile InkDecCfg &c = cfg_ro();
    volatile InkMailbox &m = mb();
    const uint32_t tile_bytes =
        (wfmt == INK_WFMT_BFP4 || wfmt == INK_WFMT_BFP4_NT) ? 144u
        : (wfmt == INK_WFMT_BF16_T || wfmt == INK_WFMT_BF16_NT) ? 512u
        : 272u;
    const uint32_t vc = c.bank_sub & 3u;
    const uint32_t full_strip_bytes = total_k_tiles * tile_bytes;
    const uint32_t full_stride = (full_strip_bytes + 4095u) & ~4095u;
    // Cap ring at 0x34000 (208 KiB) whenever multi-pass x_pass_n > 0 (leaves 432 KiB for X_1, X_2, X_3!), else 0x58000 (352 KiB)
    const uint32_t ring_cap = (w_ring_cap > 0u) ? w_ring_cap : ((x_pass_n > 0u) ? 0x34000u : 0x58000u);
    const uint32_t max_kt_per_pass = (full_stride * ((n_strips < 4u) ? n_strips : 4u) <= ring_cap) ? total_k_tiles : 128u;
    const uint32_t x_tile_b = rg * 256u;

    for (uint32_t first_t = 0u; first_t < total_k_tiles; first_t += max_kt_per_pass) {
        const uint32_t ct = (total_k_tiles - first_t < max_kt_per_pass) ? (total_k_tiles - first_t) : max_kt_per_pass;
        const uint32_t chunk_bytes = ct * tile_bytes;
        const uint32_t stride = (chunk_bytes + 4095u) & ~4095u;
        uint32_t ring_slots = ring_cap / stride;
        if (ring_slots > 8u) ring_slots = 8u;
        const uint32_t min_slots = (n_strips < 4u) ? n_strips : 4u;
        if (ring_slots < min_slots) ring_slots = min_slots;

        // Configure Tensix for MVMUL_MT (cached by wfmt; TRISC0 sets reg 65/112/113, TRISC2 restores reg 71)
        const uint32_t mt_cfg_key = 0x80000000u | wfmt;
        if (g_mvmul_cfg_key != mt_cfg_key) {
            const uint32_t wdf = (wfmt == INK_WFMT_BFP4 || wfmt == INK_WFMT_BFP4_NT)     ? uint32_t(DataFormat::BFP4)
                                 : (wfmt == INK_WFMT_BF16_T || wfmt == INK_WFMT_BF16_NT) ? uint32_t(DataFormat::BF16)
                                                                                         : uint32_t(DataFormat::BFP8);
            const uint32_t transpose =
                (wfmt == INK_WFMT_BF16_NT || wfmt == INK_WFMT_BFP4_NT || wfmt == INK_WFMT_BFP8_NT) ? 0u : 1u;
            const uint32_t bf16 = uint32_t(DataFormat::BF16);
            const uint32_t fp32 = uint32_t(DataFormat::FP32);
            ten_cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
            ten_cfg(12u, 64u << 16);
            ten_cfg(18u, 1u);
            ten_cfg(64u, (16u << 16) | 0x10u | wdf);
            ten_cfg(68u, 0u);
            ten_cfg(70u, 0x00000001u);
            ten_cfg(71u, 0u);
            ten_cfg(72u, wdf | (transpose << 8));
            ten_cfg(73u, 0x03u);
            ten_cfg(86u, (16u << 16) | 16u);
            ten_cfg(120u, bf16);
            ten_cfg(121u, 0x03u);
            (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
            FENCE();
            g_mvmul_cfg_key = mt_cfg_key;
        }

        m.cmd = INK_WCMD_MVMUL_MT;
        m.num_strips = n_strips;
        m.k_tiles = ct;
        m.wfmt = wfmt;
        m.num_rows = (x_blk_sz > 0u) ? x_blk_sz : 16u;
        m.w_ring_slots = ring_slots;
        m.w_ring_stride = stride;
        m.out_base_l1 = out_base_l1;
        m.out_stride = 512u;
        m.x_act_addr = x_act_addr + first_t * x_tile_b;
        m.vec_src0 = (x_blk_sz > 0u) ? x_act_addr2 : ((x_act_addr2 != 0u) ? (x_act_addr2 + first_t * x_tile_b) : 0u);
        m.x_pass_n = (x_blk_sz > 0u) ? 1u : ((x_pass_addrs != nullptr) ? x_pass_n : 0u);
        if (x_blk_sz == 0u && x_pass_n > 0u && x_pass_addrs != nullptr) {
            for (uint32_t i = 0u; i < x_pass_n; ++i) m.x_pass_addrs[i] = x_pass_addrs[i] + first_t * x_tile_b;
        }
        m.w_base_l1 = w_ring_base;
        m.num_sub = rg;
        m.x_sub_stride = rg;
        m.vec_mode = (x_blk_sz > 0u) ? 3u : 2u;
        m.pack_l1_acc = (first_t > 0u) ? 1u : 0u;
        m.w_ready = 0u;
        m.w_free = 0u;
        m.out_ready = 0u;
        FENCE();

        const uint32_t seq = ++g_worker_seq;
        m.go = seq;
        FENCE();
        while (m.sem_init_done != seq) { FENCE(); }

        uint32_t issued = 0u, landed = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        uint32_t slot_rd_target[8]{};
        const uint32_t max_inflight = (chunk_bytes > 20480u) ? 2u : 4u;
        uint32_t iss_slot = 0u, lnd_slot = 0u;
        volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + 2u * 4u);

        while (landed < n_strips) {
            while (issued < n_strips && (issued - landed) < max_inflight &&
                   (issued < ring_slots || (*unpacked_gpr & 0xFFFFu) > (issued - ring_slots))) {
                noc0_read_chunked(src_coord, dram_addrs[issued] + first_t * tile_bytes,
                                  w_ring_base + iss_slot * stride, chunk_bytes, iss_slot & 7u, vc, rd_issued);
                slot_rd_target[iss_slot] = rd_issued;
                if (++iss_slot == ring_slots) iss_slot = 0u;
                ++issued;
            }
            while (landed < issued) {
                if ((int32_t)(PHYS_RD32(kNoc0RdResp) - slot_rd_target[lnd_slot]) < 0 ||
                    !noc_id_idle(kNoc0, lnd_slot & 7u)) {
                    break;
                }
                ++landed;
                m.w_ready = landed;
                FENCE();
                if (++lnd_slot == ring_slots) lnd_slot = 0u;
            }
        }
        while (m.done[2] != seq || m.done[3] != seq || m.done[4] != seq) { FENCE(); }
        FENCE();
    }
}

[[gnu::noinline]] static void run_mvmul_mt_range(uint32_t src_coord, uint32_t bank_dram_base, uint32_t s0, uint32_t s1,
                                                 uint32_t total_k_tiles, uint32_t strip_bytes, uint32_t wfmt,
                                                 uint32_t rg, uint32_t x_act_addr = INK_X_ACT_ADDR,
                                                 uint32_t out_base_l1 = INK_LOCAL_OUT_ADDR,
                                                 uint32_t x_act_addr2 = 0u,
                                                 uint32_t x_pass_n = 0u,
                                                 const uint32_t *x_pass_addrs = nullptr,
                                                 uint32_t w_ring_base = INK_W_RING_ADDR,
                                                 uint32_t w_ring_cap = 0u) {
    if (s1 <= s0) return;
    const uint32_t n = s1 - s0;
    uint32_t addrs[64];
    for (uint32_t i = 0u; i < n; ++i) addrs[i] = bank_dram_base + (s0 + i) * strip_bytes;
    run_mvmul_mt_list(src_coord, addrs, n, total_k_tiles, wfmt, rg, x_act_addr, out_base_l1, x_act_addr2,
                      x_pass_n, x_pass_addrs, w_ring_base, w_ring_cap);
}

// L1-resident MVMUL_MT (weights already staged in INK_W_RING_ADDR, stride bytes per strip, k_tiles <= 128).
// Powers Tensix FPU FlashAttention (Q @ K^T with BF16_T and P @ V with BF16_NT) with ZERO DRAM weight reads!
[[gnu::noinline]] static void run_mvmul_mt_l1(uint32_t n_strips, uint32_t k_tiles, uint32_t stride,
                                              uint32_t wfmt, uint32_t rg, uint32_t x_act_addr,
                                              uint32_t out_base_l1, uint32_t w_base_l1) {
    if (n_strips == 0u || k_tiles == 0u) return;
    volatile InkMailbox &m = mb();
    const uint32_t mt_cfg_key = 0x80000000u | wfmt;
    if (g_mvmul_cfg_key != mt_cfg_key) {
        const bool is_bf16 = (wfmt == INK_WFMT_BF16_T || wfmt == INK_WFMT_BF16_NT);
        const bool prev_bf16 = (g_mvmul_cfg_key == (0x80000000u | INK_WFMT_BF16_T) ||
                                g_mvmul_cfg_key == (0x80000000u | INK_WFMT_BF16_NT));
        const bool is_bfp8 = (wfmt == INK_WFMT_BFP8 || wfmt == INK_WFMT_BFP8_NT);
        const bool prev_bfp8 = (g_mvmul_cfg_key == (0x80000000u | INK_WFMT_BFP8) ||
                                g_mvmul_cfg_key == (0x80000000u | INK_WFMT_BFP8_NT));
        const uint32_t transpose =
            (wfmt == INK_WFMT_BF16_NT || wfmt == INK_WFMT_BFP4_NT || wfmt == INK_WFMT_BFP8_NT) ? 0u : 1u;
        if ((is_bf16 && prev_bf16) || (is_bfp8 && prev_bfp8)) {
            // Fast 1-register T <-> NT toggle for FA2 (Q@K^T <-> P@V)!
            const uint32_t df = is_bf16 ? uint32_t(DataFormat::BF16) : uint32_t(DataFormat::BFP8);
            ten_cfg(72u, df | (transpose << 8));
            (void)PHYS_RD32(TENSIX_CFG_BASE + 72u * 4u);
            FENCE();
        } else {
            const uint32_t wdf = (wfmt == INK_WFMT_BFP4 || wfmt == INK_WFMT_BFP4_NT) ? uint32_t(DataFormat::BFP4)
                                 : is_bf16                                           ? uint32_t(DataFormat::BF16)
                                                                                     : uint32_t(DataFormat::BFP8);
            const uint32_t bf16 = uint32_t(DataFormat::BF16);
            const uint32_t fp32 = uint32_t(DataFormat::FP32);
            ten_cfg(1u, (wdf << 17) | (bf16 << 21) | (fp32 << 25) | (1u << 29));
            ten_cfg(12u, 64u << 16);
            ten_cfg(18u, 1u);
            ten_cfg(64u, (16u << 16) | 0x10u | wdf);
            ten_cfg(68u, 0u);
            ten_cfg(70u, 0x00000001u);
            ten_cfg(71u, 0u);
            ten_cfg(72u, wdf | (transpose << 8));
            ten_cfg(73u, 0x03u);
            ten_cfg(86u, (16u << 16) | 16u);
            ten_cfg(120u, bf16);
            ten_cfg(121u, 0x03u);
            (void)PHYS_RD32(TENSIX_CFG_BASE + 121u * 4u);
            FENCE();
        }
        g_mvmul_cfg_key = mt_cfg_key;
    }
    m.cmd = INK_WCMD_MVMUL_MT;
    m.num_strips = n_strips;
    m.k_tiles = k_tiles;
    m.wfmt = wfmt;
    m.num_rows = 16u;
    m.w_ring_slots = n_strips;
    m.w_ring_stride = stride;
    m.out_base_l1 = out_base_l1;
    m.out_stride = 512u;
    m.x_act_addr = x_act_addr;
    m.vec_src0 = 0u;
    m.x_pass_n = 0u;
    m.w_base_l1 = w_base_l1;
    m.num_sub = rg;
    m.x_sub_stride = rg;
    m.vec_mode = 2u;
    m.pack_l1_acc = 0u;
    m.w_ready = n_strips;
    m.w_free = 0u;
    m.out_ready = 0u;
    FENCE();
    const uint32_t seq = ++g_worker_seq;
    m.go = seq;
    FENCE();
    while (m.done[2] != seq || m.done[3] != seq || m.done[4] != seq) { FENCE(); }
    FENCE();
}

// Per-core sharded state for M <= 64 rows (7 * 8 KiB = 56 KiB <= 64 KiB INK_STATE_L1_ADDR!)
// Cold block/loop states (bs[0..3], pre_loop_h, pre_loop_bs0, prev_s0, prev_s1) live in per-bank mt_work DRAM
// and are staged on-demand in kMtColdL1 (0x110000..0x118000, 32 KiB).
struct MtStateL1 {
    float h[64][32];
    float block_res[64][32]; // also holds resid[64][32] after attn_sconv + is_bnd!
    float x_q[64][32];
    float x_k[64][32];
    float x_v[64][32];
    float tmp0[64][32];
    float tmp1[64][32];
};
static_assert(sizeof(MtStateL1) <= 65536u, "MtStateL1 fits in 64 KiB INK_STATE_L1_ADDR");

static constexpr uint32_t kMtX1Dim    = INK_X_ACT_ADDR + 144u * 1024u; // 0x06E000 (144 KiB pass 1 for dim=2304)
static constexpr uint32_t kMtX1Wo     = INK_X_ACT_ADDR + 192u * 1024u; // 0x07A000 (192 KiB pass 1 for wo=3072)
static constexpr uint32_t kMtExpX64   = 0x092000u;                     //  96 KiB MoE exp_x when M > 32
static constexpr uint32_t kMtRing64   = 0x0AA000u;                     // 384 KiB w_ring when M > 32 (0x0AA000..0x10A000)
static constexpr uint32_t kMtRing64Cap = 0x060000u;
static constexpr uint32_t kMtColdL1   = 0x110000u;                     //  32 KiB cold state staging (bs[0..3] or prev_s0/s1)

static inline MtStateL1 &mt_st() { return *(MtStateL1 *)INK_STATE_L1_ADDR; }

static void run_ink_sfpu(uint32_t mode, uint32_t n_blk, uint32_t n_sub,
                         uint32_t x_addr, uint32_t w_addr, uint32_t out_addr,
                         uint32_t vec0 = 0u, uint32_t vec1 = 0u);
static inline void run_ink_cpu_par();

// 120-core sum-reduction of up to 1024 floats:
//   - n <= 256: uses INK_REDUCE_BUF_ADDR (stride 1024 B) + 32-wide TRISC1 SFPU when n >= 64
//   - 256 < n <= 1024: uses INK_LOCAL_OUT_ADDR (stride 4096 B, 96 KiB <= 128 KiB) + 5-RISC parallel sum!
//     (eliminates 6->1 allreduce splits in mt_block_res & 2->1 splits in msg_queries on M=64!)
[[gnu::noipa, gnu::optimize("O3")]] static void mt_allreduce_sum_f32(const float *local_vals, float *global_out, uint32_t n) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t nb_words = (n + 3u) & ~3u;
    const uint32_t bytes = nb_words * 4u;
    const bool big = (n > 256u);
    const uint32_t sub_base = big ? INK_LOCAL_OUT_ADDR : INK_REDUCE_BUF_ADDR;
    const uint32_t bnk_base = big ? (INK_LOCAL_OUT_ADDR + 65536u) : (INK_REDUCE_BUF_ADDR + 16384u);
    const uint32_t slot_b = big ? 4096u : 1024u;
    const bool use_sfpu = (!big && n >= 64u);
    const uint32_t n_blk = (n + 63u) >> 6;
    if (c.bank_sub > 0u) {
        uint32_t src_l1 = (uint32_t)local_vals;
        if (src_l1 >= 0x180000u) {
            src_l1 = bnk_base;
            copy_u32(src_l1, (uint32_t)local_vals, n);
        }
        FENCE();
        noc0_write_nb(c.all_coords[c.dram_bank], sub_base + c.bank_sub * slot_b, src_l1, bytes);
        noc0_wait_writes();
    } else {
        copy_u32(sub_base, (uint32_t)local_vals, n);
    }
    sync_chip_bank_reduce(
        [&]() {
            const uint32_t bw = c.bank_workers;
            if (big) {
                volatile InkMailbox &m = mb();
                m.vec_mode = INK_CPU_MT_UNORM;
                m.num_rows = 9u;
                m.x_act_addr = sub_base;
                m.num_strips = n;
                m.num_sub = bw;
                m.k_tiles = 1024u;
                run_ink_cpu_par();
            } else if (use_sfpu) {
                FENCE();
                run_ink_sfpu(INK_SFPU_REDUCE_SUM, n_blk, bw, sub_base, 0u, sub_base);
            } else {
                auto *rbuf = (float *)sub_base;
                for (uint32_t i = 0u; i < n; ++i) {
                    float s = rbuf[i];
                    for (uint32_t sub = 1u; sub < bw; ++sub) s += rbuf[sub * 256u + i];
                    rbuf[i] = s;
                }
            }
            if (c.core_rank > 0u) {
                FENCE();
                noc0_write_nb(c.core0_noc0, bnk_base + c.dram_bank * slot_b, sub_base, bytes);
                noc0_wait_writes();
            } else {
                copy_u32(bnk_base, sub_base, n);
            }
        },
        [&]() {
            if (big) {
                volatile InkMailbox &m = mb();
                m.vec_mode = INK_CPU_MT_UNORM;
                m.num_rows = 9u;
                m.x_act_addr = bnk_base;
                m.num_strips = n;
                m.num_sub = 8u;
                m.k_tiles = 1024u;
                run_ink_cpu_par();
            } else if (use_sfpu) {
                FENCE();
                run_ink_sfpu(INK_SFPU_REDUCE_SUM, n_blk, 8u, bnk_base, 0u, bnk_base);
            } else {
                auto *out = (float *)bnk_base;
                for (uint32_t i = 0u; i < n; ++i) {
                    out[i] = out[i] + out[256u + i] + out[512u + i] + out[768u + i] +
                             out[1024u + i] + out[1280u + i] + out[1536u + i] + out[1792u + i];
                }
            }
            FENCE();
            noc0_mcast_all(bnk_base, bnk_base, bytes);
        });
    copy_u32((uint32_t)global_out, bnk_base, n);
}

// Multi-row unweighted RMSNorm on sharded [M][n_el] (M <= 64, 5-RISC parallel!)
static void mt_sharded_unorm(const float in_s[64][32], float out_s[64][32], uint32_t M, uint32_t n_el) {
    auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 4864u);
    auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 5120u);
    {
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_UNORM;
        m.num_rows = 0u;
        m.x_act_addr = (uint32_t)in_s;
        m.w_base_l1 = 0u;
        m.out_base_l1 = INK_KV_SCRATCH_ADDR + 4864u;
        m.num_strips = n_el;
        m.num_sub = M;
        run_ink_cpu_par();
    }
    mt_allreduce_sum_f32(lssq, gssq, M);
    for (uint32_t r = 0u; r < M; ++r) gssq[r] = gl_rv::fast_rsqrt(gssq[r] * kInvDim + kRmsEps);
    {
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_UNORM;
        m.num_rows = 1u;
        m.x_act_addr = (uint32_t)in_s;
        m.w_base_l1 = INK_KV_SCRATCH_ADDR + 5120u;
        m.out_base_l1 = (uint32_t)out_s;
        m.num_strips = n_el;
        m.num_sub = M;
        run_ink_cpu_par();
    }
}

// Multi-row weighted RMSNorm -> pack compact BF16 into Core 0 INK_X_ACT_ADDR (1 or 2 passes for M<=64) & mcast!
[[gnu::noinline, gnu::optimize("Os")]] static void mt_rmsnorm_and_mcast_x(const float in_s[64][32], uint32_t norm_w_dram, uint32_t M, uint32_t R_p,
                                   uint32_t ds0, uint32_t dsn) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t n_el = dsn * 16u;
    const uint32_t n_xp = (M > 32u) ? 2u : 1u;
    auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 4864u);
    auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 5120u);
    {
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_UNORM;
        m.num_rows = 0u;
        m.x_act_addr = (uint32_t)in_s;
        m.w_base_l1 = 0u;
        m.out_base_l1 = INK_KV_SCRATCH_ADDR + 4864u;
        m.num_strips = n_el;
        m.num_sub = M;
        run_ink_cpu_par();
    }
    const uint32_t ds0_al = ds0 & ~1u;
    const uint32_t al_off = (ds0 & 1u) * 16u;
    const uint32_t rd_bytes = (((ds0 + dsn - ds0_al) * 32u) + 63u) & ~63u;
    auto *nw_bf16 = (uint16_t *)(INK_AUX_L1_ADDR + 36864u) + al_off;
    noc0_read_fast(c.dram_noc0, norm_w_dram + ds0_al * 32u, INK_AUX_L1_ADDR + 36864u, rd_bytes);
    auto *nw = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
    for (uint32_t i = 0u; i < n_el; ++i) nw[i] = bf16_to_f32(nw_bf16[i]);

    mt_allreduce_sum_f32(lssq, gssq, M);

    auto *inv_buf = (float *)(INK_KV_SCRATCH_ADDR + 4224u);
    for (uint32_t r = 0u; r < M; ++r) inv_buf[r] = gl_rv::fast_rsqrt(gssq[r] * kInvDim + kRmsEps);
    const uint32_t tile_bytes = R_p * 32u;
    for (uint32_t xp = 0u; xp < n_xp; ++xp) {
        const uint32_t r0 = xp * 32u;
        const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
        const uint32_t dst_x = (xp == 0u) ? INK_X_ACT_ADDR : kMtX1Dim;
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_PACK_NORM;
        m.x_act_addr = (uint32_t)&in_s[r0][0];
        m.w_base_l1 = (uint32_t)(inv_buf + r0);
        m.vec_src0 = INK_KV_SCRATCH_ADDR + 4096u;
        m.out_base_l1 = INK_KV_SCRATCH_ADDR;
        m.num_strips = dsn;
        m.num_sub = mp;
        m.k_tiles = R_p;
        run_ink_cpu_par();
        for (uint32_t s = 0u; s < dsn; ++s) {
            const uint32_t g_strip = (ds0 + s) * 8u + c.dram_bank;
            noc0_write_nb(c.core0_noc0, dst_x + g_strip * tile_bytes,
                          INK_KV_SCRATCH_ADDR + s * tile_bytes, tile_bytes);
        }
        noc0_wait_writes();
    }
    sync_chip_then_root([&]() { noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, n_xp * INK_DIM_STRIPS * tile_bytes); });
}

// Multi-row pack sharded FP32 [M][n_el] -> compact BF16 in INK_X_ACT_ADDR (1 or 2 passes) & mcast!
[[gnu::noinline, gnu::optimize("Os")]] static void mt_f32_mcast_x(const float in_s[64][32], uint32_t M, uint32_t R_p, uint32_t ds0, uint32_t dsn) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t n_xp = (M > 32u) ? 2u : 1u;
    const uint32_t tile_bytes = R_p * 32u;
    auto *ones = (float *)(INK_KV_SCRATCH_ADDR + 4224u);
    for (uint32_t r = 0u; r < 32u; ++r) ones[r] = 1.0f;
    for (uint32_t xp = 0u; xp < n_xp; ++xp) {
        const uint32_t r0 = xp * 32u;
        const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
        const uint32_t dst_x = (xp == 0u) ? INK_X_ACT_ADDR : kMtX1Dim;
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_PACK_NORM;
        m.x_act_addr = (uint32_t)&in_s[r0][0];
        m.w_base_l1 = INK_KV_SCRATCH_ADDR + 4224u;
        m.vec_src0 = 0u;
        m.out_base_l1 = INK_KV_SCRATCH_ADDR;
        m.num_strips = dsn;
        m.num_sub = mp;
        m.k_tiles = R_p;
        run_ink_cpu_par();
        for (uint32_t s = 0u; s < dsn; ++s) {
            const uint32_t g_strip = (ds0 + s) * 8u + c.dram_bank;
            noc0_write_nb(c.core0_noc0, dst_x + g_strip * tile_bytes,
                          INK_KV_SCRATCH_ADDR + s * tile_bytes, tile_bytes);
        }
        noc0_wait_writes();
    }
    sync_chip_then_root([&]() { noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, n_xp * INK_DIM_STRIPS * tile_bytes); });
}

// Multi-row BlockAttentionResidual (nq = 1 or 3, nb = 1..4, M <= 64; stages bs[0..nb-1] from d_cold -> kMtColdL1!)
[[gnu::noinline, gnu::optimize("Os")]] static void mt_block_res(uint32_t q_dram, uint32_t nq, uint32_t nb, const float partial[64][32],
                         float (*out0)[32], float (*out1)[32], float (*out2)[32],
                         uint32_t M, uint32_t ds0, uint32_t dsn, uint32_t d_cold) {
    const volatile InkDecCfg &c = cfg_ro();
    MtStateL1 &st = mt_st();
    const uint32_t n_el = dsn * 16u;
    mt_sharded_unorm(partial, st.tmp1, M, n_el);

    // Stage bs[0..nb-1] from per-core cold DRAM into kMtColdL1 (contiguous single read when M==64!)
    const uint32_t row_bytes = M * 128u;
    if (nb > 0u) {
        if (M == 64u) {
            noc0_read_fast(c.dram_noc0, d_cold, kMtColdL1, nb * 8192u);
        } else {
            for (uint32_t j = 0u; j < nb; ++j) {
                noc0_read_fast(c.dram_noc0, d_cold + j * 8192u, kMtColdL1 + j * 8192u, row_bytes);
            }
        }
    }

    auto *res_q = (float *)(INK_KV_SCRATCH_ADDR + 0u);
    for (uint32_t q = 0u; q < nq; ++q) {
        noc0_read_fast(c.dram_noc0, q_dram + q * (INK_DIM_SPB * 64u) + ds0 * 64u,
                       INK_KV_SCRATCH_ADDR + q * 128u, dsn * 64u);
    }

    const uint32_t ns = nb + 1u; // <= 5
    float (*outs[3])[32] = {out0, out1, out2};
    // nq * M * ns <= 3 * 64 * 5 = 960 <= 1024 -> ALWAYS ONE single mt_allreduce_sum_f32!
    auto *ldot_all = (float *)(INK_KV_SCRATCH_ADDR + 1024u); // up to 960 floats (3,840 B)
    auto *gdot_all = (float *)(INK_KV_SCRATCH_ADDR + 5120u); // up to 960 floats (3,840 B)
    for (uint32_t q = 0u; q < nq; ++q) {
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_BRES_DOT;
        m.x_act_addr = kMtColdL1;
        m.w_base_l1 = (uint32_t)&st.tmp1[0][0];
        m.vec_src0 = (uint32_t)(res_q + q * 32u);
        m.out_base_l1 = (uint32_t)(ldot_all + q * M * ns);
        m.num_strips = n_el;
        m.num_sub = M;
        m.k_tiles = nb;
        run_ink_cpu_par();
    }
    mt_allreduce_sum_f32(ldot_all, gdot_all, nq * M * ns);
    for (uint32_t q = 0u; q < nq; ++q) {
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_BRES_MIX;
        m.x_act_addr = kMtColdL1;
        m.w_base_l1 = (uint32_t)&st.tmp1[0][0];
        m.vec_src0 = (uint32_t)(gdot_all + q * M * ns);
        m.out_base_l1 = (uint32_t)outs[q];
        m.num_strips = n_el;
        m.num_sub = M;
        m.k_tiles = nb;
        run_ink_cpu_par();
    }
}

// Multi-row Loop MessageGate (M <= 64) with FUSED PARALLEL down_x (banks 0..3) || down_m (banks 4..7)!
[[gnu::noipa, gnu::optimize("Os")]] static void mt_message_gate(float x[64][32], const float m_vec[64][32],
                            uint32_t down_dram, uint32_t forget_dram, uint32_t gain_dram,
                            uint32_t M, uint32_t rg_p, uint32_t R_p, uint32_t ds0, uint32_t dsn,
                            uint32_t pre_gx_l1 = 0u) {
    const volatile InkDecCfg &c = cfg_ro();
    const uint32_t n_el = dsn * 16u;
    const uint32_t n_xp = (M > 32u) ? 2u : 1u;
    const uint32_t strip_f32 = R_p * 16u;
    const uint32_t strip_b = R_p * 64u;
    const uint32_t tile_bytes = R_p * 32u;
    const uint32_t x_bytes = n_xp * INK_DIM_STRIPS * tile_bytes;
    const uint32_t xp_dim[2] = {INK_X_ACT_ADDR, kMtX1Dim};
    const uint32_t w_rb = (n_xp == 2u) ? kMtRing64 : INK_W_RING_ADDR;
    const uint32_t w_rc = (n_xp == 2u) ? kMtRing64Cap : 0u;

    if (pre_gx_l1 == 0u) {
        auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
        auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 4608u);
        {
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_UNORM;
            m.num_rows = 0u;
            m.x_act_addr = (uint32_t)x;
            m.w_base_l1 = (uint32_t)m_vec;
            m.out_base_l1 = INK_KV_SCRATCH_ADDR + 4096u;
            m.num_strips = n_el;
            m.num_sub = M;
            run_ink_cpu_par();
        }
        mt_allreduce_sum_f32(lssq, gssq, 2u * M);

        auto *inv_x = (float *)(INK_KV_SCRATCH_ADDR + 5120u);
        auto *inv_m = (float *)(INK_KV_SCRATCH_ADDR + 5376u);
        for (uint32_t r = 0u; r < M; ++r) {
            inv_x[r] = gl_rv::fast_rsqrt(gssq[r] * kInvDim + kRmsEps);
            inv_m[r] = gl_rv::fast_rsqrt(gssq[M + r] * kInvDim + kRmsEps);
        }
        for (uint32_t xp = 0u; xp < n_xp; ++xp) {
            const uint32_t r0 = xp * 32u;
            const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
            const uint32_t dst_x = xp_dim[xp];
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_PACK_NORM;
            m.x_act_addr = (uint32_t)&x[r0][0];
            m.w_base_l1 = (uint32_t)(inv_x + r0);
            m.vec_src0 = 0u;
            m.out_base_l1 = INK_KV_SCRATCH_ADDR;
            m.num_strips = dsn;
            m.num_sub = mp;
            m.k_tiles = R_p;
            run_ink_cpu_par();
            m.x_act_addr = (uint32_t)&m_vec[r0][0];
            m.w_base_l1 = (uint32_t)(inv_m + r0);
            m.out_base_l1 = INK_KV_SCRATCH_ADDR + 2048u;
            run_ink_cpu_par();
            for (uint32_t s = 0u; s < dsn; ++s) {
                const uint32_t g_strip = (ds0 + s) * 8u + c.dram_bank;
                noc0_write_nb(c.all_coords[0], dst_x + g_strip * tile_bytes,
                              INK_KV_SCRATCH_ADDR + s * tile_bytes, tile_bytes);
                noc0_write_nb(c.all_coords[4], dst_x + g_strip * tile_bytes,
                              INK_KV_SCRATCH_ADDR + 2048u + s * tile_bytes, tile_bytes);
            }
            noc0_wait_writes();
        }
        sync_chip();

        if (c.bank_sub == 0u && (c.dram_bank == 0u || c.dram_bank == 4u)) {
            const uint32_t b0 = c.dram_bank;
            for (uint32_t db = 1u; db < 4u; ++db) {
                noc0_write_nb(c.all_coords[b0 + db], INK_X_ACT_ADDR, INK_X_ACT_ADDR, x_bytes);
            }
            noc0_wait_writes();
        }
        sync_chip();

        if (c.bank_sub == 0u) {
            run_mvmul_mt_range(c.dram_noc0, down_dram, 0u, 1u, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, rg_p,
                               INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
            const uint32_t dst = (c.dram_bank < 4u)
                                     ? (INK_LOCAL_OUT_ADDR + 0x10000u + c.dram_bank * n_xp * strip_b)
                                     : (INK_LOCAL_OUT_ADDR + 0x14000u + (c.dram_bank - 4u) * n_xp * strip_b);
            noc0_write_nb(c.core0_noc0, dst, INK_LOCAL_OUT_ADDR, n_xp * strip_b);
            noc0_wait_writes();
        }
        pre_gx_l1 = INK_LOCAL_OUT_ADDR + 0x10000u;
    } else {
        auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
        auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 4608u);
        {
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_UNORM;
            m.num_rows = 0u;
            m.x_act_addr = (uint32_t)m_vec;
            m.w_base_l1 = 0u;
            m.out_base_l1 = INK_KV_SCRATCH_ADDR + 4096u;
            m.num_strips = n_el;
            m.num_sub = M;
            run_ink_cpu_par();
        }
        mt_allreduce_sum_f32(lssq, gssq, M);
        auto *inv_m = (float *)(INK_KV_SCRATCH_ADDR + 5120u);
        for (uint32_t r = 0u; r < M; ++r) inv_m[r] = gl_rv::fast_rsqrt(gssq[r] * kInvDim + kRmsEps);
        for (uint32_t xp = 0u; xp < n_xp; ++xp) {
            const uint32_t r0 = xp * 32u;
            const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
            const uint32_t dst_x = xp_dim[xp];
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_PACK_NORM;
            m.x_act_addr = (uint32_t)&m_vec[r0][0];
            m.w_base_l1 = (uint32_t)(inv_m + r0);
            m.vec_src0 = 0u;
            m.out_base_l1 = INK_KV_SCRATCH_ADDR;
            m.num_strips = dsn;
            m.num_sub = mp;
            m.k_tiles = R_p;
            run_ink_cpu_par();
            for (uint32_t s = 0u; s < dsn; ++s) {
                const uint32_t g_strip = (ds0 + s) * 8u + c.dram_bank;
                noc0_write_nb(c.all_coords[4], dst_x + g_strip * tile_bytes,
                              INK_KV_SCRATCH_ADDR + s * tile_bytes, tile_bytes);
            }
            noc0_wait_writes();
        }
        sync_chip();
        if (c.bank_sub == 0u && c.dram_bank == 4u) {
            for (uint32_t db = 1u; db < 4u; ++db) {
                noc0_write_nb(c.all_coords[4u + db], INK_X_ACT_ADDR, INK_X_ACT_ADDR, x_bytes);
            }
            noc0_wait_writes();
        }
        sync_chip();
        if (c.bank_sub == 0u && c.dram_bank >= 4u) {
            run_mvmul_mt_range(c.dram_noc0, down_dram, 0u, 1u, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, rg_p,
                               INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
            noc0_write_nb(c.core0_noc0, INK_LOCAL_OUT_ADDR + 0x14000u + (c.dram_bank - 4u) * n_xp * strip_b,
                          INK_LOCAL_OUT_ADDR, n_xp * strip_b);
            noc0_wait_writes();
        }
    }
    const uint32_t g_pass_b = 4u * R_p * 32u; // <= 4,096 B
    sync_chip_then_root([&]() {
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_UNORM;
        m.num_rows = 8u;
        m.x_act_addr = pre_gx_l1;
        m.w_base_l1 = INK_LOCAL_OUT_ADDR + 0x14000u;
        m.out_base_l1 = INK_X_ACT_ADDR;
        m.num_strips = R_p;
        m.num_sub = M;
        run_ink_cpu_par();
        noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, n_xp * g_pass_b);
    });

    // 3. Fused forget + gain @ g on our strips [ds0..ds0+dsn) -> 5-RISC parallel Montgomery tanh apply!
    uint32_t fg_addrs[8];
    for (uint32_t s = 0u; s < dsn; ++s) {
        fg_addrs[s] = forget_dram + (ds0 + s) * (64u * 32u);
        fg_addrs[dsn + s] = gain_dram + (ds0 + s) * (64u * 32u);
    }
    const uint32_t xp_g[2] = {INK_X_ACT_ADDR, INK_X_ACT_ADDR + g_pass_b};
    run_mvmul_mt_list(c.dram_noc0, fg_addrs, dsn * 2u, 4u, INK_WFMT_BF16_T, rg_p,
                      INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_g, w_rb, w_rc);
    {
        volatile InkMailbox &m = mb();
        m.vec_mode = INK_CPU_MT_MSGGATE;
        m.x_act_addr = INK_LOCAL_OUT_ADDR;
        m.w_base_l1 = INK_LOCAL_OUT_ADDR + dsn * strip_f32 * 4u;
        m.vec_src0 = (uint32_t)m_vec;
        m.out_base_l1 = (uint32_t)x;
        m.num_strips = dsn;
        m.num_sub = M;
        m.k_tiles = strip_f32;
        run_ink_cpu_par();
    }
}

// Multi-row hidden ShortConv with CONTIGUOUS BURST DRAM R/W on transposed [app2][sub][slot] layout!
[[gnu::noipa, gnu::optimize("Os")]] static void mt_hidden_sconv(const float in_s[64][32], float out_s[64][32], uint32_t taps_dram,
                            uint32_t app2, const uint32_t *slot_ids, const uint32_t *positions,
                            uint32_t M, uint32_t group_len, bool snap_conv, uint32_t ds0, uint32_t dsn,
                            uint32_t *defer_wr = nullptr) {
    const volatile InkDecCfg &c = cfg_ro();
    auto *tp = (float *)INK_KV_SCRATCH_ADDR;            // dsn * 256 B
    auto *hp = (float *)(INK_KV_SCRATCH_ADDR + 1024u);  // compact M * hb * 2 <= 49,152 B <= 56 KiB!
    noc0_read_fast(c.dram_noc0, taps_dram + ds0 * 256u, INK_KV_SCRATCH_ADDR, dsn * 256u);

    const uint32_t hb = dsn * 192u;
    const uint32_t hf = dsn * 48u;
    const uint32_t vc = c.bank_sub & 3u;
    auto write_burst_nb = [&](uint32_t dst_dram, uint32_t src_l1, uint32_t total_b, uint32_t &wr_iss) {
        uint32_t off = 0u;
        while (off < total_b) {
            const uint32_t ch = (total_b - off > 16384u) ? 16384u : (total_b - off);
            noc1_write_nb(c.dram_noc1, dst_dram + off, src_l1 + off, ch, wr_iss, vc);
            off += ch;
        }
    };

    if (group_len > 1u) {
        const uint32_t n_grp = (M + group_len - 1u) / group_len;
        auto *h_rd = hp;
        auto *h_wr = hp + n_grp * hf;
        bool contig_rd = (n_grp > 1u);
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t g0 = g * group_len;
            if (positions[g0] == 0u || slot_ids[g0] != slot_ids[0] + g) { contig_rd = false; break; }
        }
        if (contig_rd) {
            noc0_read_fast(c.dram_noc0, hid_conv_dram_addr(c, app2, ds0, dsn, slot_ids[0]), (uint32_t)h_rd, n_grp * hb);
        } else {
            uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
            uint32_t rd_tgt[8]{};
            bool rd_has[8]{};
            uint32_t issued = 0u, landed = 0u;
            while (landed < n_grp) {
                while (issued < n_grp && (issued - landed) < 8u) {
                    const uint32_t id = issued & 7u;
                    const uint32_t g0 = issued * group_len;
                    if (positions[g0] != 0u) {
                        noc0_read_raw(c.dram_noc0, hid_conv_dram_addr(c, app2, ds0, dsn, slot_ids[g0]),
                                      (uint32_t)(h_rd + issued * hf), hb, id, vc);
                        ++rd_iss;
                        rd_tgt[id] = rd_iss;
                        rd_has[id] = true;
                    } else {
                        float *z = h_rd + issued * hf;
                        for (uint32_t i = 0u; i < hf; ++i) z[i] = 0.0f;
                        rd_has[id] = false;
                    }
                    ++issued;
                }
                while (landed < issued) {
                    const uint32_t id = landed & 7u;
                    if (rd_has[id] && ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[id]) < 0 || !noc_id_idle(kNoc0, id))) break;
                    ++landed;
                }
            }
            FENCE();
        }
        {
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_SCONV;
            m.x_act_addr = (uint32_t)in_s;
            m.out_base_l1 = (uint32_t)out_s;
            m.w_base_l1 = (uint32_t)tp;
            m.vec_src0 = (uint32_t)h_rd;
            m.vec_out = (uint32_t)h_wr;
            m.num_strips = dsn;
            m.num_sub = M;
            m.k_tiles = group_len;
            m.num_rows = snap_conv ? 1u : 0u;
            run_ink_cpu_par();
        }
        uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
        if (snap_conv) {
            write_burst_nb(hid_snap_dram_addr(c, app2, ds0, dsn, 0u), (uint32_t)h_wr, M * hb, wr_iss);
        } else {
            for (uint32_t g = 0u; g < n_grp; ++g) {
                noc1_write_nb(c.dram_noc1, hid_conv_dram_addr(c, app2, ds0, dsn, slot_ids[g * group_len]),
                              (uint32_t)(h_wr + g * hf), hb, wr_iss, vc);
            }
        }
        if (defer_wr) *defer_wr = wr_iss;
        else noc1_wait_writes(wr_iss);
    } else {
        auto *h_rd = hp;
        auto *h_wr = hp + M * hf;
        bool contig_slots = (M > 1u);
        bool all_nz = true;
        for (uint32_t r = 0u; r < M; ++r) {
            if (slot_ids[r] != slot_ids[0] + r) contig_slots = false;
            if (positions[r] == 0u) all_nz = false;
        }
        if (contig_slots && all_nz) {
            noc0_read_fast(c.dram_noc0, hid_conv_dram_addr(c, app2, ds0, dsn, slot_ids[0]), (uint32_t)h_rd, M * hb);
        } else {
            uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
            uint32_t rd_tgt[8]{};
            bool rd_has[8]{};
            uint32_t issued = 0u, landed = 0u;
            while (landed < M) {
                while (issued < M && (issued - landed) < 8u) {
                    const uint32_t id = issued & 7u;
                    if (positions[issued] != 0u) {
                        noc0_read_raw(c.dram_noc0, hid_conv_dram_addr(c, app2, ds0, dsn, slot_ids[issued]),
                                      (uint32_t)(h_rd + issued * hf), hb, id, vc);
                        ++rd_iss;
                        rd_tgt[id] = rd_iss;
                        rd_has[id] = true;
                    } else {
                        float *z = h_rd + issued * hf;
                        for (uint32_t i = 0u; i < hf; ++i) z[i] = 0.0f;
                        rd_has[id] = false;
                    }
                    ++issued;
                }
                while (landed < issued) {
                    const uint32_t id = landed & 7u;
                    if (rd_has[id] && ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_tgt[id]) < 0 || !noc_id_idle(kNoc0, id))) break;
                    ++landed;
                }
            }
            FENCE();
        }
        {
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_SCONV;
            m.x_act_addr = (uint32_t)in_s;
            m.out_base_l1 = (uint32_t)out_s;
            m.w_base_l1 = (uint32_t)tp;
            m.vec_src0 = (uint32_t)h_rd;
            m.vec_out = (uint32_t)h_wr;
            m.num_strips = dsn;
            m.num_sub = M;
            m.k_tiles = 1u;
            m.num_rows = 0u;
            run_ink_cpu_par();
        }
        uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
        if (contig_slots) {
            write_burst_nb(hid_conv_dram_addr(c, app2, ds0, dsn, slot_ids[0]), (uint32_t)h_wr, M * hb, wr_iss);
        } else {
            for (uint32_t r = 0u; r < M; ++r) {
                noc1_write_nb(c.dram_noc1, hid_conv_dram_addr(c, app2, ds0, dsn, slot_ids[r]),
                              (uint32_t)(h_wr + r * hf), hb, wr_iss, vc);
            }
        }
        if (defer_wr) *defer_wr = wr_iss;
        else noc1_wait_writes(wr_iss);
    }
}

// Shared -O3 K-repack helper (saves ~2.5 KiB of duplicated BRISC code across FA2 paths!)
[[maybe_unused, gnu::noipa, gnu::optimize("O3")]] static void mt_repack_k_64(const uint16_t *k_buf, uint32_t cnt, uint32_t dst_addr) {
    const uint32_t ns_k = (cnt + 15u) >> 4;
    for (uint32_t sk = 0u; sk < ns_k; ++sk) {
        const uint32_t k0 = sk * 16u;
        const uint32_t kc = (cnt - k0 < 16u) ? (cnt - k0) : 16u;
        auto *ws_base = (uint32_t *)(dst_addr + sk * 4096u);
        for (uint32_t ci = 0u; ci < kc; ++ci) {
            const auto *src32 = (const uint32_t *)(k_buf + (k0 + ci) * 128u);
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                uint32_t *dst32 = ws_base + kt * 128u + ci * 8u;
                const uint32_t *sp32 = src32 + kt * 8u;
                dst32[0] = sp32[0]; dst32[1] = sp32[1]; dst32[2] = sp32[2]; dst32[3] = sp32[3];
                dst32[4] = sp32[4]; dst32[5] = sp32[5]; dst32[6] = sp32[6]; dst32[7] = sp32[7];
            }
        }
        for (uint32_t ci = kc; ci < 16u; ++ci)
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                uint32_t *dst32 = ws_base + kt * 128u + ci * 8u;
                dst32[0] = dst32[1] = dst32[2] = dst32[3] = dst32[4] = dst32[5] = dst32[6] = dst32[7] = 0u;
            }
    }
}

// ---- Unified M=1..32 Step (Prefill, MTP Verify, AND B=1..32 Concurrent Decode!) ----

[[gnu::optimize("Os")]] static void cmd_step_mt() {
    const volatile InkDecCfg &c = cfg_ro();
    volatile InkDecCmd &cmd = cmd_rw();
    MtStateL1 &st = mt_st();

    const uint32_t cyc_start = wall_clock();
    uint32_t cyc_attn = 0u, cyc_gu = 0u, cyc_dn = 0u, cyc_glue = 0u, cyc_lmh = 0u;
    uint32_t fa_wait = 0u, fa_rep = 0u, fa_fpu = 0u, fa_soft = 0u;

    // Load InkMtDesc from scratch ch 0 into L1 (off 4 KiB BRISC stack!)
    auto &desc = *(InkMtDesc *)(INK_AUX_L1_ADDR + 40960u);
    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_MT_DESC,
                   INK_AUX_L1_ADDR + 40960u, sizeof(InkMtDesc));

    const uint32_t M = desc.M;
    const uint32_t n_xp = (M > 32u) ? 2u : 1u;
    const uint32_t rg_p = (M > 32u) ? 4u : ((M + 7u) >> 3); // 1..4 per pass
    const uint32_t R_p = rg_p * 8u;                         // 8, 16, 24, 32 per pass
    const uint32_t flags = desc.flags;
    const bool causal_seq = (flags & 8u) != 0u;
    const bool capture_taps = (flags & 16u) != 0u;
    const bool snap_conv = (flags & 32u) != 0u;
    const uint32_t group_len = (desc.group_len > 1u) ? desc.group_len : (causal_seq ? M : 1u);
    const uint32_t bank = c.dram_bank;
    const uint32_t sub = c.bank_sub;
    const uint32_t bw = c.bank_workers;

    const uint32_t ds0 = strip_range_start(INK_DIM_SPB, sub, bw);
    const uint32_t dsn = strip_range_count(INK_DIM_SPB, sub, bw);
    const uint32_t n_el = dsn * 16u;
    const uint32_t strip_f32 = R_p * 16u;
    const uint32_t xp_dim[2] = {INK_X_ACT_ADDR, kMtX1Dim};
    const uint32_t xp_wo[2]  = {INK_X_ACT_ADDR, kMtX1Wo};
    const uint32_t w_rb = (n_xp == 2u) ? kMtRing64 : INK_W_RING_ADDR;
    const uint32_t w_rc = (n_xp == 2u) ? kMtRing64Cap : 0u;
    const uint32_t row_bytes = M * 128u;

    // Helper: save sharded FP32 [M][n_el] as BF16 strip-major [tap_idx][18 strips][64 rows][16 BF16] in INK_DSCR_MTP_TAPS!
    auto save_mtp_tap = [&](uint32_t tap_idx, const float src_s[64][32]) {
        const uint32_t tap_base = c.scratch_dram_addr + INK_DSCR_MTP_TAPS + tap_idx * (INK_DIM_SPB * INK_MTP_TAP_STRIP_B);
        auto *buf = (uint16_t *)INK_KV_SCRATCH_ADDR; // dsn * 2048 B <= 4096 B
        const uint32_t wr_bytes = ((M * 32u) + 63u) & ~63u;
        for (uint32_t s = 0u; s < dsn; ++s) {
            uint16_t *dst = buf + s * 1024u;
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t k = 0u; k < 16u; ++k) dst[r * 16u + k] = fast_f32_to_bf16(src_s[r][s * 16u + k]);
            }
            for (uint32_t r = M; r < (wr_bytes >> 5); ++r)
                for (uint32_t k = 0u; k < 16u; ++k) dst[r * 16u + k] = 0u;
        }
        FENCE();
        uint32_t wr = PHYS_RD32(kNoc1WrAck);
        for (uint32_t s = 0u; s < dsn; ++s) {
            noc1_write_nb(c.dram_noc1, tap_base + (ds0 + s) * INK_MTP_TAP_STRIP_B,
                          INK_KV_SCRATCH_ADDR + s * 2048u, wr_bytes, wr, sub & 3u);
        }
        noc1_wait_writes(wr);
    };

    // Load pre-normed embed inputs [M, 2304] FP32 from ch 0 -> sharded st.h[r][n_el]
    for (uint32_t r = 0u; r < M; ++r) {
        for (uint32_t s = 0u; s < dsn; ++s) {
            const uint32_t g_strip = (ds0 + s) * 8u + bank;
            noc0_read_fast(c.dram_ch_noc0[0],
                           c.scratch_dram_addr + INK_DSCR_X_IN + r * (INK_DIM * 4u) + g_strip * 64u,
                           (uint32_t)&st.h[r][s * 16u], 64u);
        }
    }

    // Precompute log-scale tau[r] for full-attention layers
    float tau_full[64];
    for (uint32_t r = 0u; r < M; ++r) {
        tau_full[r] = (desc.pos[r] + 1u > 8192u)
                          ? (1.0f + kLogScaleAlpha * fast_logf_ge1(float(desc.pos[r] + 1u) * kLogScaleInvFloor))
                          : 1.0f;
    }

    // Per-bank DRAM work area offsets (inside INK_DSCR_MT_WORK, 8 MiB/bank, sized for M <= 64):
    const uint32_t mt_work = c.scratch_dram_addr + INK_DSCR_MT_WORK;
    const uint32_t d_Q    = mt_work + 0x00000u; // 96 KiB
    const uint32_t d_G    = mt_work + 0x18000u; // 96 KiB
    const uint32_t d_R    = mt_work + 0x30000u; // 12 KiB
    const uint32_t d_S    = mt_work + 0x34000u; //  8 KiB
    const uint32_t d_K    = mt_work + 0x36000u; // 32 KiB
    const uint32_t d_V    = mt_work + 0x3E000u; // 32 KiB
    const uint32_t d_DV   = mt_work + 0x46000u; //  2 KiB (dk[64][4] + dv[64][4])
    const uint32_t d_cold = mt_work + 0x100000u + sub * 65536u; // 8 * 8 KiB cold state per core (bs[0..3], pre_loop_h/bs0, prev_s0/s1)

    uint32_t nb_bs = 0u;
    uint32_t full_slot = 0u;
    uint32_t swa_slot = 0u;

    for (uint32_t app = 0u; app < INK_NUM_APPS; ++app) {
        uint32_t l = 0u, pass = 0u;
        if (app < 6u) { l = app; pass = 0u; }
        else if (app < 18u) { l = app; pass = 0u; }
        else if (app < 30u) { l = 6u + (app - 18u); pass = 1u; }
        else if (app < 42u) { l = 6u + (app - 30u); pass = 2u; }
        else { l = 18u + (app - 42u); pass = 0u; }

        const uint32_t t_g0 = wall_clock();

        // Capture MTP target feature taps (input hidden of app 5, 23, 41!)
        if (capture_taps) {
            if (app == 5u) save_mtp_tap(0u, st.h);
            else if (app == 23u) save_mtp_tap(1u, st.h);
            else if (app == 41u) save_mtp_tap(2u, st.h);
        }

        if (app == 6u) {
            // Save pre_loop_h (slot 4) and pre_loop_bs0 (copy slot 0 -> slot 5) in d_cold
            noc0_read_fast(c.dram_noc0, d_cold + 0u * 8192u, kMtColdL1, row_bytes);
            FENCE();
            uint32_t wr = PHYS_RD32(kNoc1WrAck);
            noc1_write_nb(c.dram_noc1, d_cold + 4u * 8192u, (uint32_t)&st.h[0][0], row_bytes, wr, sub & 3u);
            noc1_write_nb(c.dram_noc1, d_cold + 5u * 8192u, kMtColdL1, row_bytes, wr, sub & 3u);
            noc1_wait_writes(wr);
        } else if (app == 18u || app == 30u) {
            // Save prev_s1 = unorm(h) (slot 7), prev_s0 = bs[2] (slot 6); restore h = pre_loop_h (slot 4), bs[0] = pre_loop_bs0 (slot 5)
            mt_sharded_unorm(st.h, st.tmp1, M, n_el);
            noc0_read_fast(c.dram_noc0, d_cold + 2u * 8192u, kMtColdL1, row_bytes);
            noc0_read_fast(c.dram_noc0, d_cold + 5u * 8192u, kMtColdL1 + 8192u, row_bytes);
            noc0_read_fast(c.dram_noc0, d_cold + 4u * 8192u, (uint32_t)&st.h[0][0], row_bytes);
            FENCE();
            uint32_t wr = PHYS_RD32(kNoc1WrAck);
            noc1_write_nb(c.dram_noc1, d_cold + 6u * 8192u, kMtColdL1, row_bytes, wr, sub & 3u);
            noc1_write_nb(c.dram_noc1, d_cold + 7u * 8192u, (uint32_t)&st.tmp1[0][0], row_bytes, wr, sub & 3u);
            noc1_write_nb(c.dram_noc1, d_cold + 0u * 8192u, kMtColdL1 + 8192u, row_bytes, wr, sub & 3u);
            noc1_wait_writes(wr);
            nb_bs = 1u;
        }

        const volatile InkLayerDesc &ld = layer_ro(l);
        const bool is_full = (ld.is_full != 0u);
        const bool is_loop = (ld.is_loop != 0u);
        const bool is_bnd = (ld.is_boundary != 0u);

        noc0_read_fast(c.my_noc0, (uint32_t)&st.h[0][0], (uint32_t)&st.block_res[0][0], row_bytes);

        // 1. Attention BlockAttentionResidual
        if (l == 0u) {
            noc0_read_fast(c.my_noc0, (uint32_t)&st.h[0][0], (uint32_t)&st.x_q[0][0], row_bytes);
        } else if (is_full) {
            mt_block_res(ld.attn_res_q_dram, 3u, nb_bs, st.h, st.x_q, st.x_k, st.x_v, M, ds0, dsn, d_cold);
        } else {
            mt_block_res(ld.attn_res_q_dram, 1u, nb_bs, st.h, st.x_q, nullptr, nullptr, M, ds0, dsn, d_cold);
        }

        // 2. Loop message weights w0[4][M] + Q/K/V MessageGates
        const bool has_msg = (is_loop && pass > 0u);
        auto *msg_w0_l1 = (float *)(INK_KV_SCRATCH_ADDR + 6144u); // 4 * 64 = 256 floats = 1024 B (off stack!)
        if (has_msg) {
            const uint32_t j = l - INK_LOOP_START;
            // Stage prev_s0 (kMtColdL1) and prev_s1 (kMtColdL1 + 8192u) from d_cold
            noc0_read_fast(c.dram_noc0, d_cold + 6u * 8192u, kMtColdL1, row_bytes);
            noc0_read_fast(c.dram_noc0, d_cold + 7u * 8192u, kMtColdL1 + 8192u, row_bytes);
            auto *ldot = (float *)(INK_KV_SCRATCH_ADDR + 1024u); // up to 512 floats (2 KiB)
            auto *gdot = (float *)(INK_KV_SCRATCH_ADDR + 3072u); // up to 512 floats (2 KiB)
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t mq_off = (j * 4u + k) * (INK_DIM_SPB * 64u) + ds0 * 64u;
                noc0_read_fast(c.dram_noc0, c.msg_queries_dram + mq_off, INK_KV_SCRATCH_ADDR, dsn * 64u);
                volatile InkMailbox &m = mb();
                m.vec_mode = INK_CPU_MT_UNORM;
                m.num_rows = 6u;
                m.x_act_addr = kMtColdL1;
                m.w_base_l1 = kMtColdL1 + 8192u;
                m.vec_src0 = INK_KV_SCRATCH_ADDR;
                m.out_base_l1 = (uint32_t)(ldot + k * M * 2u);
                m.num_strips = n_el;
                m.num_sub = M;
                run_ink_cpu_par();
            }
            const uint32_t tot_mq = M * 8u;
            mt_allreduce_sum_f32(ldot, gdot, tot_mq);
            for (uint32_t k = 0u; k < 4u; ++k)
                for (uint32_t r = 0u; r < M; ++r)
                    msg_w0_l1[k * 64u + r] = fast_sigmoidf(gdot[(k * M + r) * 2u] - gdot[(k * M + r) * 2u + 1u]);
            if (!is_full) {
                noc0_read_fast(c.my_noc0, (uint32_t)&st.x_q[0][0], (uint32_t)&st.x_k[0][0], row_bytes);
                noc0_read_fast(c.my_noc0, (uint32_t)&st.x_q[0][0], (uint32_t)&st.x_v[0][0], row_bytes);
                mt_sharded_unorm(st.x_q, st.tmp0, M, n_el);
                mt_f32_mcast_x(st.tmp0, M, R_p, ds0, dsn);
                const uint32_t strip_b = R_p * 64u;
                if (sub == 0u && bank < 4u) {
                    uint32_t d_addrs[3] = {ld.ctrl_down_dram[0], ld.ctrl_down_dram[1], ld.ctrl_down_dram[2]};
                    run_mvmul_mt_list(c.dram_noc0, d_addrs, 3u, INK_DIM / 16u, INK_WFMT_BF16_T, rg_p,
                                      INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        for (uint32_t xp = 0u; xp < n_xp; ++xp) {
                            noc0_write_nb(c.core0_noc0,
                                          INK_LOCAL_OUT_ADDR + 0x18000u + (k * 4u * n_xp + bank * n_xp + xp) * strip_b,
                                          INK_LOCAL_OUT_ADDR + (xp * 3u + k) * strip_b, strip_b);
                        }
                    }
                    noc0_wait_writes();
                }
                sync_chip();
                float (*x_ptrs[3])[32] = {st.x_q, st.x_k, st.x_v};
                for (uint32_t k = 0u; k < 3u; ++k) {
                    {
                        volatile InkMailbox &m = mb();
                        m.vec_mode = INK_CPU_MT_UNORM;
                        m.num_rows = 2u;
                        m.x_act_addr = kMtColdL1;
                        m.w_base_l1 = kMtColdL1 + 8192u;
                        m.vec_src0 = (uint32_t)(msg_w0_l1 + k * 64u);
                        m.out_base_l1 = (uint32_t)&st.tmp1[0][0];
                        m.num_strips = n_el;
                        m.num_sub = M;
                        run_ink_cpu_par();
                    }
                    mt_message_gate(x_ptrs[k], st.tmp1, ld.ctrl_down_dram[k], ld.ctrl_forget_dram[k], ld.ctrl_gain_dram[k],
                                    M, rg_p, R_p, ds0, dsn, INK_LOCAL_OUT_ADDR + 0x18000u + k * 4u * n_xp * strip_b);
                }
            } else {
                float (*x_ptrs[3])[32] = {st.x_q, st.x_k, st.x_v};
                for (uint32_t k = 0u; k < 3u; ++k) {
                    {
                        volatile InkMailbox &m = mb();
                        m.vec_mode = INK_CPU_MT_UNORM;
                        m.num_rows = 2u;
                        m.x_act_addr = kMtColdL1;
                        m.w_base_l1 = kMtColdL1 + 8192u;
                        m.vec_src0 = (uint32_t)(msg_w0_l1 + k * 64u);
                        m.out_base_l1 = (uint32_t)&st.tmp1[0][0];
                        m.num_strips = n_el;
                        m.num_sub = M;
                        run_ink_cpu_par();
                    }
                    mt_message_gate(x_ptrs[k], st.tmp1, ld.ctrl_down_dram[k], ld.ctrl_forget_dram[k], ld.ctrl_gain_dram[k],
                                    M, rg_p, R_p, ds0, dsn);
                }
            }
        }

        cyc_glue += wall_clock() - t_g0;
        const uint32_t t_a0 = wall_clock();

        // 3. Attention Projections (MVMUL_MT with 1 or 2 passes -> write per-strip to bank's mt_work DRAM)
        const bool same_qkv = (!is_full && !has_msg);
        mt_rmsnorm_and_mcast_x(st.x_q, ld.norm0_dram, M, R_p, ds0, dsn);

        auto scatter_mt_strips_nb = [&](uint32_t dst_dram_base, uint32_t dst_row_floats, uint32_t strip_off,
                                        uint32_t out_idx, uint32_t n_st_total, uint32_t out_l1_base, uint32_t &wr_iss) {
            for (uint32_t xp = 0u; xp < n_xp; ++xp) {
                const uint32_t r0 = xp * 32u;
                const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
                const float *sp = (const float *)out_l1_base + (xp * n_st_total + out_idx) * strip_f32;
                for (uint32_t r = 0u; r < mp; ++r) {
                    noc1_write_nb(c.dram_noc1,
                                  dst_dram_base + ((r0 + r) * dst_row_floats + strip_off * 16u) * 4u,
                                  (uint32_t)(sp + r * 16u), 64u, wr_iss, sub & 3u);
                }
            }
        };

        // 3a+3b: wq(24) + wgate(24) = 48 spb BFP4_NT
        {
            const uint32_t s0 = strip_range_start(48u, sub, bw);
            const uint32_t sn = strip_range_count(48u, sub, bw);
            if (sn > 0u) {
                uint32_t addrs[8];
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    addrs[i] = (idx < 24u) ? (ld.wq_dram + idx * (INK_DIM * 9u))
                                           : (ld.wgate_dram + (idx - 24u) * (INK_DIM * 9u));
                }
                run_mvmul_mt_list(c.dram_noc0, addrs, sn, INK_DIM / 16u, INK_WFMT_BFP4_NT, rg_p,
                                  INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
                uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    if (idx < 24u) scatter_mt_strips_nb(d_Q, 384u, idx, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                    else scatter_mt_strips_nb(d_G, 384u, idx - 24u, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                }
                noc1_wait_writes(wr_iss);
            }
        }
        // 3c+3d: wr_sink(5) [+ wk(8) + wv(8) if same_qkv]
        if (same_qkv) {
            const uint32_t s0 = strip_range_start(21u, sub, bw);
            const uint32_t sn = strip_range_count(21u, sub, bw);
            if (sn > 0u) {
                uint32_t addrs[4];
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    if (idx < 5u) addrs[i] = ld.wr_sink_dram + idx * (INK_DIM * 17u);
                    else if (idx < 13u) addrs[i] = ld.wk_dram + (idx - 5u) * (INK_DIM * 17u);
                    else addrs[i] = ld.wv_dram + (idx - 13u) * (INK_DIM * 17u);
                }
                run_mvmul_mt_list(c.dram_noc0, addrs, sn, INK_DIM / 16u, INK_WFMT_BFP8, rg_p,
                                  INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
                uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
                for (uint32_t i = 0u; i < sn; ++i) {
                    const uint32_t idx = s0 + i;
                    if (idx < 3u) scatter_mt_strips_nb(d_R, 48u, idx, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                    else if (idx < 5u) scatter_mt_strips_nb(d_S, 32u, idx - 3u, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                    else if (idx < 13u) scatter_mt_strips_nb(d_K, 128u, idx - 5u, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                    else scatter_mt_strips_nb(d_V, 128u, idx - 13u, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                }
                noc1_wait_writes(wr_iss);
            }
        } else {
            {
                const uint32_t s0 = strip_range_start(5u, sub, bw);
                const uint32_t sn = strip_range_count(5u, sub, bw);
                if (sn > 0u) {
                    run_mvmul_mt_range(c.dram_noc0, ld.wr_sink_dram, s0, s0 + sn, INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, rg_p,
                                       INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
                    uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t i = 0u; i < sn; ++i) {
                        const uint32_t st_i = s0 + i;
                        if (st_i < 3u) scatter_mt_strips_nb(d_R, 48u, st_i, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                        else scatter_mt_strips_nb(d_S, 32u, st_i - 3u, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                    }
                    noc1_wait_writes(wr_iss);
                }
            }
            auto run_kv_sconv_proj = [&](uint32_t proj_dram, uint32_t dv_off) {
                const uint32_t n_pairs = (M + 1u) >> 1;
                if (sub >= n_pairs) return;
                noc0_read_fast(c.dram_noc0, proj_dram, INK_KV_SCRATCH_ADDR, 4u * INK_DIM * 4u);
                auto *d_out = (float *)(INK_KV_SCRATCH_ADDR + 40960u);
                uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
                for (uint32_t rp = sub; rp < n_pairs; rp += bw) {
                    float *dst = d_out + rp * 8u;
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_ATTN;
                    m.num_rows = 0u;
                    m.x_act_addr = INK_KV_SCRATCH_ADDR;
                    m.w_base_l1 = xp_dim[0];
                    m.vec_src0 = xp_dim[1];
                    m.out_base_l1 = (uint32_t)dst;
                    m.num_strips = rp * 2u;
                    m.num_sub = M;
                    m.k_tiles = R_p;
                    run_ink_cpu_par();
                    noc1_write_nb(c.dram_noc1, d_DV + dv_off + rp * 32u, (uint32_t)dst, 32u, wr_iss, sub & 3u);
                }
                noc1_wait_writes(wr_iss);
            };
            // x_k -> wk (+ dyn_k if full)
            mt_rmsnorm_and_mcast_x(st.x_k, is_full ? ld.norm1_dram : ld.norm0_dram, M, R_p, ds0, dsn);
            {
                const uint32_t s0 = strip_range_start(INK_KV_SPB, sub, bw);
                const uint32_t sn = strip_range_count(INK_KV_SPB, sub, bw);
                if (sn > 0u) {
                    run_mvmul_mt_range(c.dram_noc0, ld.wk_dram, s0, s0 + sn, INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, rg_p,
                                       INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
                    uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t i = 0u; i < sn; ++i) scatter_mt_strips_nb(d_K, 128u, s0 + i, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                    noc1_wait_writes(wr_iss);
                }
            }
            if (is_full) run_kv_sconv_proj(ld.k_sconv_proj_dram, 0u);
            // x_v -> wv (+ dyn_v if full)
            mt_rmsnorm_and_mcast_x(st.x_v, is_full ? ld.norm2_dram : ld.norm0_dram, M, R_p, ds0, dsn);
            {
                const uint32_t s0 = strip_range_start(INK_KV_SPB, sub, bw);
                const uint32_t sn = strip_range_count(INK_KV_SPB, sub, bw);
                if (sn > 0u) {
                    run_mvmul_mt_range(c.dram_noc0, ld.wv_dram, s0, s0 + sn, INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, rg_p,
                                       INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
                    uint32_t wr_iss = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t i = 0u; i < sn; ++i) scatter_mt_strips_nb(d_V, 128u, s0 + i, i, sn, INK_LOCAL_OUT_ADDR, wr_iss);
                    noc1_wait_writes(wr_iss);
                }
            }
            if (is_full) run_kv_sconv_proj(ld.v_sconv_proj_dram, 1024u);
        }
        sync_chip();

        // 4. K/V conv + L2Clip(K) + RMSNorm(V) + write KV rows to cache!
        //    - If group_len > 1: parallelize across groups g = sub, sub+bw, ... (U=1..8 concurrent spec users in parallel!)
        //    - If group_len == 1 (plain B=1..32): all 15 cores process rows r = sub, sub+bw, ... in parallel!
        if (group_len > 1u) {
            const uint32_t n_groups = (M + group_len - 1u) / group_len;
            if (n_groups == 1u && sub < 2u) {
                // 2-way parallel K (sub=0) and V (sub=1) conv + KV cache write + snap_conv for U=1!
                const bool is_v = (sub == 1u);
                const uint32_t slot = desc.slot_id[0];
                const uint32_t kv_hist_dram = kv_conv_dram_addr(c, slot, app) + (is_v ? 1536u : 0u);
                auto *taps = (float *)INK_KV_SCRATCH_ADDR;           // 2048 B
                auto *hist = (float *)(INK_KV_SCRATCH_ADDR + 2048u); // 1536 B
                auto *d_all = (float *)(INK_KV_SCRATCH_ADDR + 4096u);// 512 B
                auto *pt_row = (uint16_t *)(INK_KV_SCRATCH_ADDR + 6144u);
                auto *x_all = (float *)INK_LOCAL_OUT_ADDR;
                noc0_read_fast(c.dram_noc0, is_v ? ld.v_sconv_dram : ld.k_sconv_dram, INK_KV_SCRATCH_ADDR, 2048u);
                noc0_read_fast(c.dram_noc0, is_v ? d_V : d_K, INK_LOCAL_OUT_ADDR, M * 512u);
                if (is_full) {
                    noc0_read_fast(c.dram_noc0, d_DV + (is_v ? 1024u : 0u), INK_KV_SCRATCH_ADDR + 4096u, 1024u);
                    const uint32_t max_b = (desc.pos[M - 1u] / INK_KV_BLOCK_SIZE) + 1u;
                    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                                   INK_KV_SCRATCH_ADDR + 6144u, ((max_b * 2u) + 63u) & ~63u);
                }
                if (desc.pos[0] == 0u) {
                    for (uint32_t i = 0u; i < 384u; ++i) hist[i] = 0.0f;
                } else {
                    noc0_read_fast(c.dram_noc0, kv_hist_dram, INK_KV_SCRATCH_ADDR + 2048u, 1536u);
                }
                float *h0 = hist, *h1 = hist + 128u, *h2 = hist + 256u;
                uint32_t wr = PHYS_RD32(kNoc1WrAck);
                for (uint32_t r = 0u; r < M; ++r) {
                    const uint32_t pos = desc.pos[r];
                    float *xp = x_all + r * 128u;
                    const float d0 = is_full ? d_all[r * 4u + 0u] : 0.f, d1 = is_full ? d_all[r * 4u + 1u] : 0.f;
                    const float d2 = is_full ? d_all[r * 4u + 2u] : 0.f, d3 = is_full ? d_all[r * 4u + 3u] : 0.f;
                    float n2 = 0.0f;
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        const float x0 = bf16_to_f32(fast_f32_to_bf16(xp[d]));
                        const float y = (taps[d] + d0) * x0 + (taps[128u + d] + d1) * h0[d] +
                                        (taps[256u + d] + d2) * h1[d] + (taps[384u + d] + d3) * h2[d];
                        h2[d] = h1[d]; h1[d] = h0[d]; h0[d] = x0;
                        xp[d] = y; n2 += y * y;
                    }
                    float sc;
                    if (!is_v) {
                        const float knorm = n2 * gl_rv::fast_rsqrt(n2 + 1e-12f);
                        sc = kQkL2Clip * gl_rv::fast_rcp(knorm + 1e-6f);
                        if (sc > 1.0f) sc = 1.0f;
                    } else {
                        sc = gl_rv::fast_rsqrt(n2 * kInv128 + kRmsEps);
                    }
                    const uint32_t sl = r & 3u;
                    const uint32_t kv_l1 = INK_KV_SCRATCH_ADDR + 12288u + sl * 256u;
                    auto *kv_s = (uint16_t *)kv_l1;
                    for (uint32_t d = 0u; d < 128u; ++d) kv_s[d] = fast_f32_to_bf16(xp[d] * sc);
                    FENCE();
                    if (is_full) {
                        const uint32_t blk = pt_row[pos / INK_KV_BLOCK_SIZE];
                        const uint32_t oib = pos % INK_KV_BLOCK_SIZE;
                        const uint32_t sbase = c.full_kv_base + blk * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                        if (is_v) kv_write_v_tok_nb(c.dram_noc1, sbase, true, oib, kv_l1, wr, sub & 3u, INK_KV_SCRATCH_ADDR + 36864u);
                        else kv_write_k_tok_nb(c.dram_noc1, sbase, true, oib, kv_l1, wr, sub & 3u, INK_KV_SCRATCH_ADDR + 36864u);
                        noc1_wait_writes(wr);
                    } else {
                        const uint32_t rp = pos & (INK_SWA_WINDOW - 1u);
                        const uint32_t sbase = c.swa_kv_base + slot * INK_SWA_KV_USER_BANK + swa_slot * INK_SWA_KV_SLOT_BYTES;
                        if (is_v) kv_write_v_tok_nb(c.dram_noc1, sbase, false, rp, kv_l1, wr, sub & 3u);
                        else kv_write_k_tok_nb(c.dram_noc1, sbase, false, rp, kv_l1, wr, sub & 3u);
                    }
                    if (snap_conv) {
                        const uint32_t snap_l1 = INK_KV_SCRATCH_ADDR + 16384u + sl * 1536u;
                        copy_u32(snap_l1, INK_KV_SCRATCH_ADDR + 2048u, 384u);
                        FENCE();
                        const uint32_t snap_dram = kv_snap_dram_addr(c, r, app) + (is_v ? 1536u : 0u);
                        noc1_write_nb(c.dram_noc1, snap_dram, snap_l1, 1536u, wr, sub & 3u);
                    }
                }
                if (!snap_conv) {
                    FENCE();
                    noc1_write_nb(c.dram_noc1, kv_hist_dram, INK_KV_SCRATCH_ADDR + 2048u, 1536u, wr, sub & 3u);
                }
                noc1_wait_writes(wr);
            } else if (n_groups > 1u && sub < n_groups) {
                auto *ktaps = (float *)INK_KV_SCRATCH_ADDR;
                auto *vtaps = (float *)(INK_KV_SCRATCH_ADDR + 2048u);
                auto *kvhist = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
                auto *dk_all = (float *)(INK_KV_SCRATCH_ADDR + 8192u);
                auto *dv_all = (float *)(INK_KV_SCRATCH_ADDR + 9216u);
                auto *pt_row = (uint16_t *)(INK_KV_SCRATCH_ADDR + 12288u);
                noc0_read_fast(c.dram_noc0, ld.k_sconv_dram, INK_KV_SCRATCH_ADDR, 2048u);
                noc0_read_fast(c.dram_noc0, ld.v_sconv_dram, INK_KV_SCRATCH_ADDR + 2048u, 2048u);
                if (is_full) noc0_read_fast(c.dram_noc0, d_DV, INK_KV_SCRATCH_ADDR + 8192u, 2048u);

                for (uint32_t g = sub; g < n_groups; g += bw) {
                    const uint32_t g0 = g * group_len;
                    const uint32_t g1 = (g0 + group_len < M) ? (g0 + group_len) : M;
                    const uint32_t gc = g1 - g0;
                    const uint32_t slot = desc.slot_id[g0];
                    const uint32_t kv_hist_dram = kv_conv_dram_addr(c, slot, app);
                    noc0_read_fast(c.dram_noc0, d_K + g0 * 512u, INK_LOCAL_OUT_ADDR, gc * 512u);
                    noc0_read_fast(c.dram_noc0, d_V + g0 * 512u, INK_LOCAL_OUT_ADDR + 16384u, gc * 512u);
                    auto *k_all = (float *)INK_LOCAL_OUT_ADDR;
                    auto *v_all = (float *)(INK_LOCAL_OUT_ADDR + 16384u);
                    if (is_full) {
                        const uint32_t max_b = (desc.pos[g1 - 1u] / INK_KV_BLOCK_SIZE) + 1u;
                        noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                                       INK_KV_SCRATCH_ADDR + 12288u, ((max_b * 2u) + 63u) & ~63u);
                    }
                    if (desc.pos[g0] == 0u) {
                        for (uint32_t i = 0u; i < 768u; ++i) kvhist[i] = 0.0f;
                    } else {
                        noc0_read_fast(c.dram_noc0, kv_hist_dram, INK_KV_SCRATCH_ADDR + 4096u, 3072u);
                    }
                    float *kh0 = kvhist, *kh1 = kvhist + 128u, *kh2 = kvhist + 256u;
                    float *vh0 = kvhist + 384u, *vh1 = kvhist + 512u, *vh2 = kvhist + 640u;
                    uint32_t wr = PHYS_RD32(kNoc1WrAck);
                    for (uint32_t ri = 0u; ri < gc; ++ri) {
                        const uint32_t r = g0 + ri;
                        const uint32_t pos = desc.pos[r];
                        float *kp = k_all + ri * 128u, *vp = v_all + ri * 128u;
                        const float dk0 = is_full ? dk_all[r * 4u + 0u] : 0.f, dk1 = is_full ? dk_all[r * 4u + 1u] : 0.f;
                        const float dk2 = is_full ? dk_all[r * 4u + 2u] : 0.f, dk3 = is_full ? dk_all[r * 4u + 3u] : 0.f;
                        const float dv0 = is_full ? dv_all[r * 4u + 0u] : 0.f, dv1 = is_full ? dv_all[r * 4u + 1u] : 0.f;
                        const float dv2 = is_full ? dv_all[r * 4u + 2u] : 0.f, dv3 = is_full ? dv_all[r * 4u + 3u] : 0.f;
                        float kn2 = 0.0f, vn2 = 0.0f;
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            const float kx0 = bf16_to_f32(fast_f32_to_bf16(kp[d]));
                            const float ky = (ktaps[d] + dk0) * kx0 + (ktaps[128u + d] + dk1) * kh0[d] +
                                             (ktaps[256u + d] + dk2) * kh1[d] + (ktaps[384u + d] + dk3) * kh2[d];
                            kh2[d] = kh1[d]; kh1[d] = kh0[d]; kh0[d] = kx0;
                            kp[d] = ky; kn2 += ky * ky;
                            const float vx0 = bf16_to_f32(fast_f32_to_bf16(vp[d]));
                            const float vy = (vtaps[d] + dv0) * vx0 + (vtaps[128u + d] + dv1) * vh0[d] +
                                             (vtaps[256u + d] + dv2) * vh1[d] + (vtaps[384u + d] + dv3) * vh2[d];
                            vh2[d] = vh1[d]; vh1[d] = vh0[d]; vh0[d] = vx0;
                            vp[d] = vy; vn2 += vy * vy;
                        }
                        const float knorm = kn2 * gl_rv::fast_rsqrt(kn2 + 1e-12f);
                        float ksc = kQkL2Clip * gl_rv::fast_rcp(knorm + 1e-6f);
                        if (ksc > 1.0f) ksc = 1.0f;
                        const float vinv = gl_rv::fast_rsqrt(vn2 * kInv128 + kRmsEps);
                        // 4-slot ring for kv_bf16 (512 B/slot) + snap_kv (3072 B/slot) so ALL writes pipeline!
                        const uint32_t sl = ri & 3u;
                        const uint32_t kv_l1 = INK_KV_SCRATCH_ADDR + 16384u + sl * 512u;
                        auto *kv_s = (uint16_t *)kv_l1;
                        for (uint32_t d = 0u; d < 128u; ++d) {
                            kv_s[d] = fast_f32_to_bf16(kp[d] * ksc);
                            kv_s[128u + d] = fast_f32_to_bf16(vp[d] * vinv);
                        }
                        FENCE();
                        if (is_full) {
                            const uint32_t blk = pt_row[pos / INK_KV_BLOCK_SIZE];
                            const uint32_t oib = pos % INK_KV_BLOCK_SIZE;
                            const uint32_t sbase = c.full_kv_base + blk * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                            kv_write_k_tok_nb(c.dram_noc1, sbase, true, oib, kv_l1, wr, sub & 3u, INK_KV_SCRATCH_ADDR + 36864u);
                            kv_write_v_tok_nb(c.dram_noc1, sbase, true, oib, kv_l1 + 256u, wr, sub & 3u, INK_KV_SCRATCH_ADDR + 37888u);
                            noc1_wait_writes(wr);
                        } else {
                            const uint32_t rp = pos & (INK_SWA_WINDOW - 1u);
                            const uint32_t sbase = c.swa_kv_base + slot * INK_SWA_KV_USER_BANK + swa_slot * INK_SWA_KV_SLOT_BYTES;
                            kv_write_k_tok_nb(c.dram_noc1, sbase, false, rp, kv_l1, wr, sub & 3u);
                            kv_write_v_tok_nb(c.dram_noc1, sbase, false, rp, kv_l1 + 256u, wr, sub & 3u);
                        }
                        if (snap_conv) {
                            const uint32_t snap_l1 = INK_KV_SCRATCH_ADDR + 20480u + sl * 3072u;
                            copy_u32(snap_l1, INK_KV_SCRATCH_ADDR + 4096u, 768u);
                            FENCE();
                            const uint32_t snap_dram = kv_snap_dram_addr(c, r, app);
                            noc1_write_nb(c.dram_noc1, snap_dram, snap_l1, 3072u, wr, sub & 3u);
                        }
                    }
                    if (!snap_conv) {
                        FENCE();
                        noc1_write_nb(c.dram_noc1, kv_hist_dram, INK_KV_SCRATCH_ADDR + 4096u, 3072u, wr, sub & 3u);
                    }
                    noc1_wait_writes(wr);
                }
            }
            sync_chip();
        } else if (sub < M) {
            // 15-way parallel multi-slot K/V conv (2-way K||V on 5-RISC!) + KV cache write (ZERO barrier needed after!)
            auto *kvhist = (float *)(INK_KV_SCRATCH_ADDR + 4096u);
            auto *pt_row = (uint16_t *)(INK_KV_SCRATCH_ADDR + 12288u);
            noc0_read_fast(c.dram_noc0, ld.k_sconv_dram, INK_KV_SCRATCH_ADDR, 2048u);
            noc0_read_fast(c.dram_noc0, ld.v_sconv_dram, INK_KV_SCRATCH_ADDR + 2048u, 2048u);
            if (is_full) noc0_read_fast(c.dram_noc0, d_DV, INK_KV_SCRATCH_ADDR + 8192u, 2048u);
            for (uint32_t r = sub; r < M; r += bw) {
                const uint32_t slot = desc.slot_id[r];
                const uint32_t pos = desc.pos[r];
                const uint32_t kv_hist_dram = kv_conv_dram_addr(c, slot, app);
                noc0_read_fast(c.dram_noc0, d_K + r * 512u, INK_LOCAL_OUT_ADDR, 512u);
                noc0_read_fast(c.dram_noc0, d_V + r * 512u, INK_LOCAL_OUT_ADDR + 512u, 512u);
                if (is_full) {
                    const uint32_t max_b = (pos / INK_KV_BLOCK_SIZE) + 1u;
                    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                                   INK_KV_SCRATCH_ADDR + 12288u, ((max_b * 2u) + 63u) & ~63u);
                }
                if (pos == 0u) {
                    for (uint32_t i = 0u; i < 768u; ++i) kvhist[i] = 0.0f;
                } else {
                    noc0_read_fast(c.dram_noc0, kv_hist_dram, INK_KV_SCRATCH_ADDR + 4096u, 3072u);
                }
                {
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_ATTN;
                    m.num_rows = 7u;
                    m.x_act_addr = INK_KV_SCRATCH_ADDR;
                    m.w_base_l1 = INK_KV_SCRATCH_ADDR + 4096u;
                    m.vec_src0 = INK_KV_SCRATCH_ADDR + 8192u;
                    m.vec_src1 = INK_LOCAL_OUT_ADDR;
                    m.out_base_l1 = INK_KV_SCRATCH_ADDR + 16384u;
                    m.num_strips = r;
                    m.num_sub = is_full ? 1u : 0u;
                    run_ink_cpu_par();
                }
                uint32_t wr = PHYS_RD32(kNoc1WrAck);
                noc1_write_nb(c.dram_noc1, kv_hist_dram, INK_KV_SCRATCH_ADDR + 4096u, 3072u, wr, sub & 3u);
                if (is_full) {
                    const uint32_t blk = pt_row[pos / INK_KV_BLOCK_SIZE];
                    const uint32_t oib = pos % INK_KV_BLOCK_SIZE;
                    const uint32_t sbase = c.full_kv_base + blk * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                    kv_write_k_tok_nb(c.dram_noc1, sbase, true, oib, INK_KV_SCRATCH_ADDR + 16384u, wr, sub & 3u, INK_KV_SCRATCH_ADDR + 18432u);
                    kv_write_v_tok_nb(c.dram_noc1, sbase, true, oib, INK_KV_SCRATCH_ADDR + 16640u, wr, sub & 3u, INK_KV_SCRATCH_ADDR + 19456u);
                } else {
                    const uint32_t rp = pos & (INK_SWA_WINDOW - 1u);
                    const uint32_t sbase = c.swa_kv_base + slot * INK_SWA_KV_USER_BANK + swa_slot * INK_SWA_KV_SLOT_BYTES;
                    kv_write_k_tok_nb(c.dram_noc1, sbase, false, rp, INK_KV_SCRATCH_ADDR + 16384u, wr, sub & 3u);
                    kv_write_v_tok_nb(c.dram_noc1, sbase, false, rp, INK_KV_SCRATCH_ADDR + 16640u, wr, sub & 3u);
                }
                noc1_wait_writes(wr);
            }
        }

        // 5. Parallel 15-core-per-bank Attention: each core handles rows r = sub, sub + bw, ...!
        //    When M % bw != 0 and leftover rows have pos >= 128, split leftover rows across all bw=15 cores (per-bank KV-split)!
        {
            const auto *rel_proj = (const uint16_t *)INK_AUX_L1_ADDR;
            auto *pt_row = (uint16_t *)(INK_AUX_L1_ADDR + 38912u);    // 4 KiB
            auto *o_bf16 = (uint16_t *)(INK_KV_SCRATCH_ADDR + 32768u); // 1.5 KiB (up to 2 rows * 24 tiles * 32 B)
            const uint32_t tile_bytes = R_p * 32u;

            const bool use_mrow = (group_len == M && M >= 16u);
            const uint32_t n_full_rows = M / bw;
            const uint32_t rem_rows = M - n_full_rows * bw;
            const uint32_t r_rem0 = n_full_rows * bw;
            uint32_t max_rem_pos = 0u;
            if (!use_mrow && rem_rows > 0u && rem_rows < bw) {
                for (uint32_t r = r_rem0; r < M; ++r) if (desc.pos[r] > max_rem_pos) max_rem_pos = desc.pos[r];
            }
            const bool use_kvsplit = (!use_mrow && rem_rows > 0u && rem_rows < bw && max_rem_pos >= 128u);
            static uint32_t g_kvsplit_ep = 0u;
            const uint32_t kvsplit_ep = use_kvsplit ? ++g_kvsplit_ep : 0u;
            if (use_kvsplit && group_len <= 1u) sync_chip(); // ensure step 4 KV writes are visible to all bank workers!
            if (use_mrow) {
                // Compute this core's contiguous row range [r_start, r_start + r_cnt), r_cnt <= 3!
                uint32_t r_start = 0u, r_cnt = 0u;
                if (group_len == M) {
                    // Single sequence (prefill M=16..32): balanced strip_range across all bw=15 cores -> max 3 rows/core!
                    r_start = strip_range_start(M, sub, bw);
                    r_cnt = strip_range_count(M, sub, bw);
                } else {
                    // Multi-user spec verify (group_len=4 or 8): 2 rows/core (aligned within group!)
                    const uint32_t n_pairs = M >> 1;
                    if (sub < n_pairs) { r_start = sub * 2u; r_cnt = 2u; }
                }
                if (r_cnt > 0u) {
                    const uint32_t max_p = desc.pos[r_start + r_cnt - 1u];
                    const uint32_t rel_n = ((max_p < INK_REL_EXTENT ? max_p : (INK_REL_EXTENT - 1u)) + 2u) & ~1u;
                    noc0_read_fast(c.dram_noc0, ld.rel_proj_dram, INK_AUX_L1_ADDR, rel_n * 32u);

                    const uint32_t n_qh = r_cnt * 3u;           // 6 or 9 Q heads
                    const uint32_t q_rg = (n_qh + 7u) >> 3;     // 1 (8 rows) or 2 (16 rows)
                    const uint32_t q_R = q_rg * 8u;             // 8 or 16
                    const uint32_t q_sf = q_R * 16u;            // 128 or 256 floats/strip
                    const uint32_t slot = desc.slot_id[r_start];
                    const uint32_t pos_last = desc.pos[r_start + r_cnt - 1u];

                    // Stage Q[3][384], G[3][384], R[3][48], S[3][32] in INK_LOCAL_OUT_ADDR + 0..10176
                    auto *qp = (float *)INK_LOCAL_OUT_ADDR;            // <= 4,608 B
                    auto *gp = (float *)(INK_LOCAL_OUT_ADDR + 4608u);  // <= 4,608 B
                    auto *rp = (float *)(INK_LOCAL_OUT_ADDR + 9216u);  // <= 576 B
                    auto *sp = (float *)(INK_LOCAL_OUT_ADDR + 9792u);  // <= 384 B
                    noc0_read_fast(c.dram_noc0, d_Q + r_start * 1536u, INK_LOCAL_OUT_ADDR, r_cnt * 1536u);
                    noc0_read_fast(c.dram_noc0, d_G + r_start * 1536u, INK_LOCAL_OUT_ADDR + 4608u, r_cnt * 1536u);
                    noc0_read_fast(c.dram_noc0, d_R + r_start * 192u, INK_LOCAL_OUT_ADDR + 9216u, r_cnt * 192u);
                    noc0_read_fast(c.dram_noc0, d_S + r_start * 128u, INK_LOCAL_OUT_ADDR + 9792u, r_cnt * 128u);

                    for (uint32_t ri = 0u; ri < r_cnt; ++ri) {
                        const float tau = is_full ? tau_full[r_start + ri] : 1.0f;
                        for (uint32_t g = 0u; g < 3u; ++g) {
                            const uint32_t h = ri * 3u + g;
                            float *qh = qp + h * 128u;
                            float n2 = 0.0f;
                            for (uint32_t d = 0u; d < 128u; ++d) { const float v = qh[d]; n2 += v * v; }
                            const float norm = n2 * gl_rv::fast_rsqrt(n2 + 1e-12f);
                            float sc = kQkL2Clip * gl_rv::fast_rcp(norm + 1e-6f);
                            if (sc > 1.0f) sc = 1.0f;
                            sc *= tau * kInvSqrt128;
                            for (uint32_t d = 0u; d < 128u; ++d) qh[d] *= sc;

                            float *rh = rp + h * 16u;
                            float rn2 = 0.0f;
                            for (uint32_t d = 0u; d < 16u; ++d) { const float v = rh[d]; rn2 += v * v; }
                            const float rnorm = rn2 * gl_rv::fast_rsqrt(rn2 + 1e-12f);
                            float rsc = kRelL2Clip * gl_rv::fast_rcp(rnorm + 1e-6f);
                            if (rsc > 1.0f) rsc = 1.0f;
                            rsc *= tau;
                            for (uint32_t d = 0u; d < 16u; ++d) rh[d] *= rsc;
                        }
                    }
                    if (is_full) {
                        const uint32_t max_b = (pos_last / INK_KV_BLOCK_SIZE) + 1u;
                        noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                                       INK_AUX_L1_ADDR + 38912u, ((max_b * 2u) + 63u) & ~63u);
                    }

                    float m_loc[9], l_loc[9];
                    auto *o_loc = (float *)(INK_LOCAL_OUT_ADDR + 12288u); // <= 9 * 128 * 4 = 4,608 B
                    for (uint32_t ri = 0u; ri < r_cnt; ++ri) {
                        for (uint32_t g = 0u; g < 3u; ++g) {
                            m_loc[ri * 3u + g] = sp[ri * 32u + bank * 3u + g];
                            l_loc[ri * 3u + g] = 1.0f;
                        }
                    }
                    for (uint32_t i = 0u; i < n_qh * 128u; ++i) o_loc[i] = 0.0f;

                    constexpr uint32_t kQBf16X = INK_KV_SCRATCH_ADDR + 36864u; // <= 4,096 B (rg=2: 8*16*32)
                    constexpr uint32_t kPBf16X = INK_KV_SCRATCH_ADDR + 40960u; // <= 2,048 B (rg=2: 4*16*32)
                    constexpr uint32_t kFpuOut = INK_LOCAL_OUT_ADDR + 20480u;  // <= 8,192 B (8*16*64)
                    auto *qx = (uint16_t *)kQBf16X;
                    for (uint32_t kt = 0u; kt < 8u; ++kt) {
                        for (uint32_t h = 0u; h < n_qh; ++h) {
                            const float *qh = qp + h * 128u + kt * 16u;
                            uint16_t *dst = qx + (kt * q_R + h) * 16u;
                            for (uint32_t d = 0u; d < 16u; ++d) dst[d] = fast_f32_to_bf16(qh[d]);
                        }
                        for (uint32_t h = n_qh; h < q_R; ++h) {
                            auto *d32 = (uint32_t *)(qx + (kt * q_R + h) * 16u);
                            d32[0] = d32[1] = d32[2] = d32[3] = d32[4] = d32[5] = d32[6] = d32[7] = 0u;
                        }
                    }

                    uint32_t r_pos[3], r_kv_start[3];
                    for (uint32_t ri = 0u; ri < r_cnt; ++ri) {
                        r_pos[ri] = desc.pos[r_start + ri];
                        r_kv_start[ri] = (!is_full && r_pos[ri] >= INK_SWA_WINDOW) ? (r_pos[ri] - INK_SWA_WINDOW + 1u) : 0u;
                    }
                    const uint32_t slot_swa_base = c.swa_kv_base + slot * INK_SWA_KV_USER_BANK + swa_slot * INK_SWA_KV_SLOT_BYTES;
                    uint32_t t = r_kv_start[0] & ~15u;
                    while (t <= pos_last) {
                        uint32_t cnt = pos_last + 1u - t;
                        if (cnt > 64u) cnt = 64u;
                        uint32_t sbase = 0u, idx_slot = 0u;
                        if (is_full) {
                            const uint32_t blk_idx = t / INK_KV_BLOCK_SIZE;
                            const uint32_t oib = t % INK_KV_BLOCK_SIZE;
                            if (cnt > INK_KV_BLOCK_SIZE - oib) cnt = INK_KV_BLOCK_SIZE - oib;
                            const uint32_t phys = pt_row[blk_idx];
                            sbase = c.full_kv_base + phys * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                            idx_slot = oib;
                        } else {
                            const uint32_t rp_idx = t & (INK_SWA_WINDOW - 1u);
                            if (cnt > INK_SWA_WINDOW - rp_idx) cnt = INK_SWA_WINDOW - rp_idx;
                            sbase = slot_swa_base;
                            idx_slot = rp_idx;
                        }
                        const uint32_t ns_k = (cnt + 15u) >> 4;
                        constexpr uint32_t kWVBase = INK_W_RING_ADDR + 16384u;
                        uint32_t rd_iss = PHYS_RD32(kNoc0RdResp);
                        kv_read_packed_nb(c.dram_noc0, sbase, is_full, idx_slot, ns_k, INK_W_RING_ADDR, kWVBase, sub & 3u, rd_iss);
                        while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                        while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
                        while (!noc_id_idle(kNoc0, 8u) || !noc_id_idle(kNoc0, 9u)) {}
                        const uint32_t v_nsk = is_full ? ((ns_k + 3u) & ~3u) : ns_k;
                        if ((cnt & 15u) != 0u || v_nsk != ns_k) {
                            ink_zero_v_tail(kWVBase | (is_full ? 1u : 0u), 0u, cnt, ns_k);
                        }
                        FENCE();
                        run_mvmul_mt_l1(ns_k, 8u, is_full ? 2176u : 4096u, is_full ? INK_WFMT_BFP8 : INK_WFMT_BF16_T, q_rg, kQBf16X, kFpuOut, INK_W_RING_ADDR);

                        const auto *qk_out = (const float *)kFpuOut;
                        float sc_blk[9][64];
                        for (uint32_t ci = 0u; ci < cnt; ++ci) {
                            const uint32_t kt_pos = t + ci;
                            const uint32_t sk = ci >> 4, ki = ci & 15u;
                            for (uint32_t ri = 0u; ri < r_cnt; ++ri) {
                                const uint32_t h0 = ri * 3u;
                                if (kt_pos >= r_kv_start[ri] && kt_pos <= r_pos[ri]) {
                                    float s0 = qk_out[sk * q_sf + (h0 + 0u) * 16u + ki];
                                    float s1 = qk_out[sk * q_sf + (h0 + 1u) * 16u + ki];
                                    float s2 = qk_out[sk * q_sf + (h0 + 2u) * 16u + ki];
                                    const uint32_t dist = r_pos[ri] - kt_pos;
                                    if (dist < INK_REL_EXTENT) {
                                        const auto *rr32 = (const uint32_t *)(rel_proj + dist * 16u);
                                        const float *rp_r = rp + h0 * 16u;
                                        for (uint32_t k = 0u; k < 8u; ++k) {
                                            const uint32_t rw = rr32[k];
                                            const float p0 = gl_rv::bits_f32(rw << 16), p1 = gl_rv::bits_f32(rw & 0xFFFF0000u);
                                            const uint32_t k2 = k * 2u;
                                            s0 += rp_r[k2] * p0 + rp_r[k2 + 1u] * p1;
                                            s1 += rp_r[16u + k2] * p0 + rp_r[16u + k2 + 1u] * p1;
                                            s2 += rp_r[32u + k2] * p0 + rp_r[32u + k2 + 1u] * p1;
                                        }
                                    }
                                    sc_blk[h0 + 0u][ci] = s0; sc_blk[h0 + 1u][ci] = s1; sc_blk[h0 + 2u][ci] = s2;
                                } else {
                                    sc_blk[h0 + 0u][ci] = sc_blk[h0 + 1u][ci] = sc_blk[h0 + 2u][ci] = -1e30f;
                                }
                            }
                        }
                        auto *px = (uint16_t *)kPBf16X;
                        {
                            auto *px32 = (uint32_t *)kPBf16X;
                            const uint32_t nw = ns_k * q_R * 8u;
                            for (uint32_t i = 0u; i < nw; ++i) px32[i] = 0u;
                        }
                        float alpha_blk[9];
                        for (uint32_t h = 0u; h < n_qh; ++h) {
                            float mb_v = sc_blk[h][0];
                            for (uint32_t ci = 1u; ci < cnt; ++ci) if (sc_blk[h][ci] > mb_v) mb_v = sc_blk[h][ci];
                            const float m_new = (mb_v > m_loc[h]) ? mb_v : m_loc[h];
                            const float a_v = gl_rv::fast_expf(m_loc[h] - m_new);
                            alpha_blk[h] = a_v;
                            float l_blk = 0.0f;
                            for (uint32_t ci = 0u; ci < cnt; ++ci) {
                                const float w = (sc_blk[h][ci] > -1e20f) ? gl_rv::fast_expf(sc_blk[h][ci] - m_new) : 0.0f;
                                l_blk += w;
                                px[((ci >> 4) * q_R + h) * 16u + (ci & 15u)] = fast_f32_to_bf16(w);
                            }
                            l_loc[h] = l_loc[h] * a_v + l_blk;
                            m_loc[h] = m_new;
                        }
                        if (is_full && v_nsk > ns_k) {
                            auto *px32 = (volatile uint32_t *)(kPBf16X + ns_k * q_R * 32u);
                            const uint32_t nw = (v_nsk - ns_k) * q_R * 8u;
                            for (uint32_t i = 0u; i < nw; ++i) px32[i] = 0u;
                        }
                        const uint32_t v_stride = v_nsk * (is_full ? 272u : 512u);
                        FENCE();
                        run_mvmul_mt_l1(8u, v_nsk, v_stride, is_full ? INK_WFMT_BFP8_NT : INK_WFMT_BF16_NT, q_rg, kPBf16X, kFpuOut, kWVBase);
                        const auto *pv_out = (const float *)kFpuOut;
                        for (uint32_t h = 0u; h < n_qh; ++h) {
                            const float a_v = alpha_blk[h];
                            float *og = o_loc + h * 128u;
                            for (uint32_t ds = 0u; ds < 8u; ++ds) {
                                const float *pvp = pv_out + ds * q_sf + h * 16u;
                                float *od = og + ds * 16u;
                                for (uint32_t d = 0u; d < 16u; ++d) od[d] = od[d] * a_v + pvp[d];
                            }
                        }
                        t += cnt;
                    }
                    // Write all r_cnt (2 or 3) rows' BF16 outputs to Core 0 INK_X_ACT_ADDR!
                    for (uint32_t ri = 0u; ri < r_cnt; ++ri) {
                        const uint32_t r = r_start + ri;
                        for (uint32_t g = 0u; g < 3u; ++g) {
                            const uint32_t h = ri * 3u + g;
                            const float inv_l = gl_rv::fast_rcp(l_loc[h]);
                            const float *gh = gp + h * 128u;
                            const float *oh = o_loc + h * 128u;
                            for (uint32_t d = 0u; d < 128u; ++d) {
                                o_bf16[ri * 384u + g * 128u + d] = fast_f32_to_bf16(oh[d] * inv_l * fast_sigmoidf(gh[d]));
                            }
                        }
                        FENCE();
                        for (uint32_t lt = 0u; lt < 24u; ++lt) {
                            const uint32_t kt = bank * 24u + lt;
                            noc0_write_nb(c.core0_noc0, INK_X_ACT_ADDR + kt * tile_bytes + r * 32u,
                                          INK_KV_SCRATCH_ADDR + 32768u + (ri * 24u + lt) * 32u, 32u);
                        }
                    }
                    noc0_wait_writes();
                }
            } else {
            // Single-row per-core path (B=1..64 plain decode, or M < 16) + per-bank KV-split for leftover rows (M % 15)!
            // Load ONLY up to max_pos distances of rel_proj [1024, 16] BF16 (64B-aligned!)
            if (sub < M || use_kvsplit) {
                uint32_t max_p = use_kvsplit ? max_rem_pos : 0u;
                for (uint32_t r = sub; r < M; r += bw) {
                    if (desc.pos[r] > max_p) max_p = desc.pos[r];
                }
                const uint32_t rel_n = ((max_p < INK_REL_EXTENT ? max_p : (INK_REL_EXTENT - 1u)) + 2u) & ~1u;
                noc0_read_fast(c.dram_noc0, ld.rel_proj_dram, INK_AUX_L1_ADDR, rel_n * 32u);
            }

            const uint32_t total_iters = use_kvsplit ? (n_full_rows + 1u) : ((sub < M) ? ((M - 1u - sub) / bw + 1u) : 0u);
            for (uint32_t it = 0u; it < total_iters; ++it) {
                uint32_t r = sub + it * bw, lsub = 0u, lcnt = 1u, owner_sub = sub;
                if (use_kvsplit && it == n_full_rows) {
                    const uint32_t base_c = bw / rem_rows;
                    const uint32_t extra_c = bw - base_c * rem_rows;
                    const uint32_t cut = (rem_rows - extra_c) * base_c;
                    uint32_t li;
                    if (sub < cut) {
                        li = sub / base_c;
                        owner_sub = li * base_c;
                        lcnt = base_c;
                    } else {
                        const uint32_t rel = sub - cut;
                        const uint32_t ei = rel / (base_c + 1u);
                        li = (rem_rows - extra_c) + ei;
                        owner_sub = cut + ei * (base_c + 1u);
                        lcnt = base_c + 1u;
                    }
                    lsub = sub - owner_sub;
                    r = r_rem0 + li;
                }
                const uint32_t slot = desc.slot_id[r];
                const uint32_t pos = desc.pos[r];
                const float tau = is_full ? tau_full[r] : 1.0f;

                auto *sp = (float *)(INK_LOCAL_OUT_ADDR + 3264u);
                auto *fa_st = (float *)(INK_LOCAL_OUT_ADDR + 3456u);
                noc0_read_fast(c.dram_noc0, d_Q + r * 1536u, INK_LOCAL_OUT_ADDR, 1536u);
                if (lsub == 0u) noc0_read_fast(c.dram_noc0, d_G + r * 1536u, INK_LOCAL_OUT_ADDR + 1536u, 1536u);
                noc0_read_fast(c.dram_noc0, d_R + r * 192u, INK_LOCAL_OUT_ADDR + 3072u, 192u);
                if (lsub == 0u) noc0_read_fast(c.dram_noc0, d_S + r * 128u, INK_LOCAL_OUT_ADDR + 3264u, 128u);

                constexpr uint32_t kQBf16X = INK_KV_SCRATCH_ADDR + 36864u;
                constexpr uint32_t kPBf16X = INK_KV_SCRATCH_ADDR + 40960u;
                constexpr uint32_t kFpuOut = INK_LOCAL_OUT_ADDR + 8192u;
                {
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_ATTN;
                    m.num_rows = 1u;
                    m.x_act_addr = INK_LOCAL_OUT_ADDR;
                    m.w_base_l1 = INK_LOCAL_OUT_ADDR + 3072u;
                    m.out_base_l1 = kQBf16X;
                    m.vec_out = gl_rv::f32_bits(tau);
                    m.k_tiles = 1u;
                    run_ink_cpu_par();
                }

                if (is_full) {
                    const uint32_t max_b = (pos / INK_KV_BLOCK_SIZE) + 1u;
                    noc0_read_fast(c.dram_ch_noc0[0], c.scratch_dram_addr + INK_DSCR_PAGE_TABLE + slot * INK_PT_SLOT_BYTES,
                                   INK_AUX_L1_ADDR + 38912u, ((max_b * 2u) + 63u) & ~63u);
                }

                auto *o_loc = (float *)(INK_LOCAL_OUT_ADDR + 4096u);
                for (uint32_t g = 0u; g < 3u; ++g) {
                    fa_st[g] = (lsub == 0u) ? sp[bank * 3u + g] : -1e30f;
                    fa_st[3u + g] = (lsub == 0u) ? 1.0f : 0.0f;
                    for (uint32_t d = 0u; d < 128u; ++d) o_loc[g * 128u + d] = 0.0f;
                }

                const uint32_t kv_start = (!is_full && pos >= INK_SWA_WINDOW) ? (pos - INK_SWA_WINDOW + 1u) : 0u;
                const uint32_t kv_len = pos + 1u - kv_start;
                uint32_t t_lo = kv_start, t_hi = pos + 1u;
                if (lcnt > 1u) {
                    const uint32_t n_ch = (kv_len + 63u) >> 6;
                    const uint32_t c0 = strip_range_start(n_ch, lsub, lcnt);
                    const uint32_t cn = strip_range_count(n_ch, lsub, lcnt);
                    t_lo = kv_start + c0 * 64u;
                    const uint32_t cand_hi = t_lo + cn * 64u;
                    t_hi = (cand_hi < pos + 1u) ? cand_hi : (pos + 1u);
                }
                const uint32_t slot_swa_base = c.swa_kv_base + slot * INK_SWA_KV_USER_BANK + swa_slot * INK_SWA_KV_SLOT_BYTES;
                // Zero-repack double-buffered 256-key tile-packed W_K/W_V directly from DRAM into w_rb!
                // Layout in w_rb (384 KiB available):
                //   +0x00000: W_K[0] (64 KiB: 16 strips * 8 tiles * 512 B)
                //   +0x10000: W_K[1] (64 KiB)
                //   +0x20000: W_V[0] (64 KiB: 8 strips * 16 tiles * 512 B)
                //   +0x30000: W_V[1] (64 KiB)
                const uint32_t kWKBuf[2] = {w_rb + 0x00000u, w_rb + 0x10000u};
                const uint32_t kWVBuf[2] = {w_rb + 0x20000u, w_rb + 0x30000u};
                auto issue_kv_read = [&](uint32_t t_pos, uint32_t b_idx, uint32_t &out_cnt, uint32_t &out_ci0,
                                         uint32_t &out_nsk, uint32_t &out_rd_iss) {
                    uint32_t c_n = t_hi - t_pos;
                    const uint32_t ci0 = t_pos & 15u;
                    if (ci0 != 0u) {
                        if (c_n > 16u - ci0) c_n = 16u - ci0;
                    } else if (c_n > 256u) {
                        c_n = 256u;
                    }
                    if (is_full) {
                        const uint32_t nsk = (ci0 + c_n + 15u) >> 4;
                        out_cnt = c_n; out_ci0 = ci0; out_nsk = nsk;
                        out_rd_iss = PHYS_RD32(kNoc0RdResp);
                        uint32_t rem = c_n, ct = t_pos, dst_sk = 0u;
                        while (rem > 0u) {
                            const uint32_t blk_idx = ct / INK_KV_BLOCK_SIZE;
                            const uint32_t oib = ct % INK_KV_BLOCK_SIZE;
                            uint32_t take = INK_KV_BLOCK_SIZE - oib;
                            if (take > rem) take = rem;
                            const uint32_t blk_nsk = ((oib & 15u) + take + 15u) >> 4;
                            const uint32_t phys = pt_row[blk_idx];
                            const uint32_t sbase = c.full_kv_base + phys * INK_FULL_KV_BLOCK_BANK + full_slot * INK_FULL_KV_SLOT_BYTES;
                            kv_read_packed_nb(c.dram_noc0, sbase, true, oib, blk_nsk,
                                              kWKBuf[b_idx], kWVBuf[b_idx], sub & 3u, out_rd_iss, nsk, dst_sk);
                            dst_sk += blk_nsk; ct += take; rem -= take;
                        }
                    } else {
                        const uint32_t rp_idx = t_pos & (INK_SWA_WINDOW - 1u);
                        if (c_n > INK_SWA_WINDOW - rp_idx) c_n = INK_SWA_WINDOW - rp_idx;
                        const uint32_t sbase = slot_swa_base;
                        const uint32_t nsk = (ci0 + c_n + 15u) >> 4;
                        out_cnt = c_n; out_ci0 = ci0; out_nsk = nsk;
                        out_rd_iss = PHYS_RD32(kNoc0RdResp);
                        kv_read_packed_nb(c.dram_noc0, sbase, false, rp_idx, nsk, kWKBuf[b_idx], kWVBuf[b_idx], sub & 3u, out_rd_iss);
                    }
                };
                auto wait_kv_read = [&](uint32_t rd_iss) {
                    while (PHYS_RD32(kNoc0 + 0u * NOC_CMD_BUF_OFFSET + NOC_CMD_CTRL) != 0u) {}
                    while ((int32_t)(PHYS_RD32(kNoc0RdResp) - rd_iss) < 0) {}
                    while (!noc_id_idle(kNoc0, 8u) || !noc_id_idle(kNoc0, 9u)) {}
                    FENCE();
                };
                constexpr uint32_t kSfpuFaSt = INK_KV_SCRATCH_ADDR; // +0x0000 m_bcast, +0x1000 l_bcast, +0x2000 alpha_bcast
                const bool use_sfpu_fa2 = (t_hi > t_lo && (t_hi - t_lo) >= 64u);
                if (use_sfpu_fa2) {
                    auto *mbc = (float *)(kSfpuFaSt + 0x0000u);
                    auto *lbc = (float *)(kSfpuFaSt + 0x1000u);
                    for (uint32_t g = 0u; g < 3u; ++g) {
                        const float mv = fa_st[g], lv = fa_st[3u + g];
                        for (uint32_t k = 0u; k < 16u; ++k) { mbc[g * 16u + k] = mv; lbc[g * 16u + k] = lv; }
                    }
                    for (uint32_t k = 0u; k < 16u; ++k) { mbc[48u + k] = -1e30f; lbc[48u + k] = 1.0f; }
                    auto *px32 = (uint32_t *)kPBf16X;
                    for (uint32_t i = 0u; i < 1024u; ++i) px32[i] = 0u;
                    FENCE();
                }
                uint32_t t = t_lo, buf = 0u;
                uint32_t cur_cnt = 0u, cur_ci0 = 0u, cur_nsk = 0u, cur_rd_iss = 0u;
                if (t < t_hi) issue_kv_read(t, buf, cur_cnt, cur_ci0, cur_nsk, cur_rd_iss);
                while (t < t_hi) {
                    const uint32_t tw0 = wall_clock();
                    wait_kv_read(cur_rd_iss);
                    const uint32_t tw1 = wall_clock();
                    fa_wait += tw1 - tw0;
                    const uint32_t cnt = cur_cnt, ci0 = cur_ci0, ns_k = cur_nsk;
                    const uint32_t cur_wk = kWKBuf[buf], cur_wv = kWVBuf[buf];
                    const uint32_t next_buf = buf ^ 1u;
                    if (t + cnt < t_hi) {
                        issue_kv_read(t + cnt, next_buf, cur_cnt, cur_ci0, cur_nsk, cur_rd_iss);
                    }
                    const uint32_t tf0 = wall_clock();
                    run_mvmul_mt_l1(ns_k, 8u, is_full ? 2176u : 4096u, is_full ? INK_WFMT_BFP8 : INK_WFMT_BF16_T, 1u, kQBf16X, kFpuOut, cur_wk);
                    const uint32_t d_lo = pos - (t + cnt - 1u);
                    uint32_t rel_out_addr = 0u;
                    if (d_lo < INK_REL_EXTENT) {
                        uint32_t d_hi = pos - t;
                        if (d_hi >= INK_REL_EXTENT) d_hi = INK_REL_EXTENT - 1u;
                        const uint32_t n_rel_st = ((d_hi - d_lo) + 16u) >> 4;
                        rel_out_addr = kFpuOut + 8192u;
                        run_mvmul_mt_l1(n_rel_st, 1u, 512u, INK_WFMT_BF16_T, 1u, kQBf16X + 2048u, rel_out_addr,
                                        INK_AUX_L1_ADDR + d_lo * 32u);
                    }
                    const uint32_t ts0 = wall_clock();
                    fa_fpu += ts0 - tf0;
                    const uint32_t v_nsk = is_full ? ((ns_k + 3u) & ~3u) : ns_k;
                    if (use_sfpu_fa2) {
                        if (rel_out_addr != 0u || ci0 != 0u || (ci0 + cnt) != ns_k * 16u || v_nsk != ns_k) {
                            volatile InkMailbox &m = mb();
                            m.vec_mode = INK_CPU_MT_ATTN;
                            m.num_rows = 5u;
                            m.x_act_addr = kFpuOut;
                            m.w_base_l1 = rel_out_addr;
                            m.vec_src0 = d_lo;
                            m.vec_src1 = cur_wv | (is_full ? 1u : 0u);
                            m.num_strips = cnt | (ci0 << 16);
                            m.num_sub = pos;
                            m.k_tiles = t;
                            run_ink_cpu_par();
                        }
                        run_ink_sfpu(INK_SFPU_FA2_SOFTMAX, 8u, ns_k, kFpuOut, kSfpuFaSt, kPBf16X);
                    } else {
                        volatile InkMailbox &m = mb();
                        m.vec_mode = INK_CPU_MT_ATTN;
                        m.num_rows = 2u;
                        m.x_act_addr = kFpuOut;
                        m.w_base_l1 = rel_out_addr;
                        m.vec_src0 = d_lo;
                        m.vec_src1 = cur_wv | (is_full ? 1u : 0u);
                        m.out_base_l1 = kPBf16X;
                        m.vec_out = INK_LOCAL_OUT_ADDR + 3456u;
                        m.num_strips = cnt | (ci0 << 16);
                        m.num_sub = pos;
                        m.k_tiles = t;
                        run_ink_cpu_par();
                    }
                    if (is_full && v_nsk > ns_k) {
                        for (uint32_t sk = ns_k; sk < v_nsk; ++sk) {
                            auto *p32 = (volatile uint32_t *)(kPBf16X + sk * 256u);
                            for (uint32_t k = 0u; k < 64u; ++k) p32[k] = 0u;
                        }
                        FENCE();
                    }
                    const uint32_t tf1 = wall_clock();
                    fa_soft += tf1 - ts0;
                    run_mvmul_mt_l1(8u, v_nsk, v_nsk * (is_full ? 272u : 512u), is_full ? INK_WFMT_BFP8_NT : INK_WFMT_BF16_NT, 1u, kPBf16X, kFpuOut, cur_wv);
                    const uint32_t ts1 = wall_clock();
                    fa_fpu += ts1 - tf1;
                    {
                        volatile InkMailbox &m = mb();
                        m.vec_mode = INK_CPU_MT_ATTN;
                        m.num_rows = 3u;
                        m.x_act_addr = kFpuOut;
                        m.w_base_l1 = use_sfpu_fa2 ? (kSfpuFaSt + 0x2000u) : (INK_LOCAL_OUT_ADDR + 3456u);
                        m.out_base_l1 = INK_LOCAL_OUT_ADDR + 4096u;
                        m.k_tiles = use_sfpu_fa2 ? 16u : 0u;
                        run_ink_cpu_par();
                    }
                    fa_soft += wall_clock() - ts1;
                    t += cnt;
                    buf = next_buf;
                }
                if (use_sfpu_fa2) {
                    const auto *mbc = (const float *)(kSfpuFaSt + 0x0000u);
                    const auto *lbc = (const float *)(kSfpuFaSt + 0x1000u);
                    for (uint32_t g = 0u; g < 3u; ++g) {
                        fa_st[g] = mbc[g * 16u];
                        fa_st[3u + g] = lbc[g * 16u];
                    }
                }

                if (lcnt > 1u) {
                    const uint32_t ep = kvsplit_ep;
                    if (lsub > 0u) {
                        auto *pkt = (float *)INK_KV_SCRATCH_ADDR;
                        for (uint32_t i = 0u; i < 6u; ++i) pkt[i] = fa_st[i];
                        pkt[6] = 0.0f; pkt[7] = 0.0f;
                        noc0_read_fast(c.my_noc0, INK_LOCAL_OUT_ADDR + 4096u, INK_KV_SCRATCH_ADDR + 32u, 1536u);
                        auto *flg = (uint32_t *)(INK_KV_SCRATCH_ADDR + 1600u);
                        flg[0] = ep; flg[1] = 0u; flg[2] = 0u; flg[3] = 0u;
                        FENCE();
                        const uint32_t owner_noc0 = c.all_coords[owner_sub * 8u + bank];
                        noc0_write_nb(owner_noc0, INK_REDUCE_BUF_ADDR + (lsub - 1u) * 1600u, INK_KV_SCRATCH_ADDR, 1568u);
                        noc0_wait_writes();
                        noc0_write_posted(owner_noc0, INK_SYNC_ARR_ADDR + 1024u + lsub * 16u, INK_KV_SCRATCH_ADDR + 1600u, 16u);
                        continue;
                    }
                    for (uint32_t w = 1u; w < lcnt; ++w) {
                        volatile uint32_t *arr = (volatile uint32_t *)(INK_SYNC_ARR_ADDR + 1024u + w * 16u);
                        while (*arr < ep) { FENCE(); }
                    }
                    FENCE();
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_ATTN;
                    m.num_rows = 8u;
                    m.x_act_addr = INK_REDUCE_BUF_ADDR;
                    m.w_base_l1 = INK_LOCAL_OUT_ADDR + 3456u;
                    m.out_base_l1 = INK_LOCAL_OUT_ADDR + 4096u;
                    m.num_strips = lcnt - 1u;
                    run_ink_cpu_par();
                }

                // 5-RISC inv_l * sigmoid(gate) -> o_bf16 and scatter 24 BF16 tiles into Core 0 INK_X_ACT_ADDR!
                {
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_ATTN;
                    m.num_rows = 4u;
                    m.x_act_addr = INK_LOCAL_OUT_ADDR + 4096u;
                    m.w_base_l1 = INK_LOCAL_OUT_ADDR + 1536u;
                    m.vec_src0 = INK_LOCAL_OUT_ADDR + 3456u;
                    m.out_base_l1 = INK_KV_SCRATCH_ADDR + 32768u;
                    run_ink_cpu_par();
                }
                FENCE();
                const uint32_t dst_x_wo = (r < 32u) ? xp_wo[0] : xp_wo[1];
                const uint32_t rl_wo = (r < 32u) ? r : (r - 32u);
                for (uint32_t lt = 0u; lt < 24u; ++lt) {
                    const uint32_t kt = bank * 24u + lt;
                    noc0_write_nb(c.core0_noc0, dst_x_wo + kt * tile_bytes + rl_wo * 32u,
                                  INK_KV_SCRATCH_ADDR + 32768u + lt * 32u, 32u);
                }
                noc0_wait_writes();
            }
            } // end else (!use_2row)
        }
        // Core 0 zeroes padding rows in X_ACT and broadcasts [n_xp][192 tiles][R_p][16] BF16!
        sync_chip_then_root([&]() {
            const uint32_t tile_bytes = R_p * 32u;
            const uint32_t last_mp = (n_xp == 2u) ? (M - 32u) : M;
            if (last_mp < R_p) {
                auto *xa = (uint16_t *)xp_wo[n_xp - 1u];
                for (uint32_t kt = 0u; kt < 192u; ++kt) {
                    for (uint32_t r = last_mp; r < R_p; ++r) {
                        for (uint32_t k = 0u; k < 16u; ++k) xa[(kt * R_p + r) * 16u + k] = 0u;
                    }
                }
                FENCE();
            }
            noc0_mcast_all(INK_X_ACT_ADDR, INK_X_ACT_ADDR, n_xp * 192u * tile_bytes);
        });

        // 6. wo projection (18 spb, K=3072 = 192 tiles, BFP8, MVMUL_MT 1 or 2 passes) -> st.tmp0[M][n_el]
        run_mvmul_mt_range(c.dram_noc0, ld.wo_dram, ds0, ds0 + dsn, INK_Q_DIM / 16u, INK_Q_DIM * 17u, INK_WFMT_BFP8, rg_p,
                           INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_wo, w_rb, w_rc);
        {
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_UNORM;
            m.num_rows = 7u;
            m.x_act_addr = INK_LOCAL_OUT_ADDR;
            m.out_base_l1 = (uint32_t)&st.tmp0[0][0];
            m.num_strips = dsn;
            m.num_sub = M;
            m.k_tiles = strip_f32;
            run_ink_cpu_par();
        }
        cyc_attn += wall_clock() - t_a0;
        const uint32_t t_g1 = wall_clock();

        // 7. Post-attn ShortConv (overlapped DRAM write!) + Block boundary + Residual
        if (is_bnd) {
            mt_hidden_sconv(st.tmp0, st.tmp1, ld.attn_sconv_dram, app * 2u, desc.slot_id, desc.pos, M, group_len, snap_conv, ds0, dsn);
            mt_sharded_unorm(st.block_res, st.tmp0, M, n_el);
            FENCE();
            noc1_write_sync(c.dram_noc1, d_cold + nb_bs * 8192u, (uint32_t)&st.tmp0[0][0], row_bytes, sub & 3u);
            ++nb_bs;
            noc0_read_fast(c.my_noc0, (uint32_t)&st.tmp1[0][0], (uint32_t)&st.block_res[0][0], row_bytes);
        } else {
            uint32_t sc_wr = 0u;
            mt_hidden_sconv(st.tmp0, st.tmp1, ld.attn_sconv_dram, app * 2u, desc.slot_id, desc.pos, M, group_len, snap_conv, ds0, dsn, &sc_wr);
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_UNORM;
            m.num_rows = 3u;
            m.x_act_addr = (uint32_t)&st.tmp1[0][0];
            m.out_base_l1 = (uint32_t)&st.block_res[0][0];
            m.num_strips = n_el;
            m.num_sub = M;
            run_ink_cpu_par();
            noc1_wait_writes(sc_wr);
        }

        // 8. MLP BlockAttentionResidual + optional Loop MLP MessageGate + post_attention_layernorm
        mt_block_res(ld.mlp_res_q_dram, 1u, nb_bs, st.block_res, st.x_q, nullptr, nullptr, M, ds0, dsn, d_cold);
        if (has_msg) {
            noc0_read_fast(c.dram_noc0, d_cold + 6u * 8192u, kMtColdL1, row_bytes);
            noc0_read_fast(c.dram_noc0, d_cold + 7u * 8192u, kMtColdL1 + 8192u, row_bytes);
            {
                volatile InkMailbox &m = mb();
                m.vec_mode = INK_CPU_MT_UNORM;
                m.num_rows = 2u;
                m.x_act_addr = kMtColdL1;
                m.w_base_l1 = kMtColdL1 + 8192u;
                m.vec_src0 = (uint32_t)(msg_w0_l1 + 3u * 64u);
                m.out_base_l1 = (uint32_t)&st.tmp1[0][0];
                m.num_strips = n_el;
                m.num_sub = M;
                run_ink_cpu_par();
            }
            mt_message_gate(st.x_q, st.tmp1, ld.ctrl_down_dram[3], ld.ctrl_forget_dram[3], ld.ctrl_gain_dram[3],
                            M, rg_p, R_p, ds0, dsn);
        }
        mt_rmsnorm_and_mcast_x(st.x_q, ld.mlp_norm_dram, M, R_p, ds0, dsn);

        cyc_glue += wall_clock() - t_g1;

        // 9. MoE Router (1 spb, BF16_T, MVMUL_MT 1 or 2 passes) -> 64-core parallel top-8 + O(128) counting sort!
        if (sub == 0u) {
            run_mvmul_mt_range(c.dram_noc0, ld.router_dram, 0u, 1u, INK_DIM / 16u, INK_DIM * 32u, INK_WFMT_BF16_T, rg_p,
                               INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
            noc0_write_nb(c.core0_noc0, INK_LOCAL_OUT_ADDR + 0x10000u + bank * n_xp * (R_p * 64u),
                          INK_LOCAL_OUT_ADDR, n_xp * R_p * 64u);
            noc0_wait_writes();
        }

        // Expert-grouped schedule struct written to INK_AUX_L1_ADDR + 32768u (~3.7 KiB <= 4 KiB) & mcast to all cores!
        // Experts with cnt > 32 (possible when M > 32) are split into <= 32-row chunks so every entry has rg_e <= 4!
        static constexpr uint32_t kMaxMtExpSlots = INK_NUM_EXPERTS + 16u; // 144 (at most 512/33 = 15 splits)
        struct MtMoeSched {
            uint32_t n_act;
            uint8_t exp_id[kMaxMtExpSlots];
            uint8_t exp_cnt[kMaxMtExpSlots];
            uint16_t exp_off[kMaxMtExpSlots];
            uint8_t row_list[INK_MAX_M64 * INK_TOP_K]; // 512 B
            float row_w[INK_MAX_M64 * INK_TOP_K];      // 2048 B (route_w * f2[e])
            float exp_f13[kMaxMtExpSlots];             // 576 B
        };
        static_assert(sizeof(MtMoeSched) <= 4096u);

        struct RowTop8 {
            uint8_t idx[8];
            uint32_t pad[2];
            float w[8]; // 48 B total (16B aligned!)
        };
        static_assert(sizeof(RowTop8) == 48u);

        const uint32_t rlog_bytes = 8u * n_xp * R_p * 64u; // <= 32,768 B
        // Core 0 appends router_bias (512 B) + f2 (512 B) after rlog and mcasts to all cores!
        sync_chip_then_root([&]() {
            noc0_read_fast(c.dram_ch_noc0[0], ld.router_bias_dram, INK_LOCAL_OUT_ADDR + 0x10000u + rlog_bytes, 512u);
            noc0_read_fast(c.dram_ch_noc0[0], ld.moe_f2_dram, INK_LOCAL_OUT_ADDR + 0x10000u + rlog_bytes + 512u, 512u);
            noc0_read_fast(c.dram_ch_noc0[0], ld.moe_f13_dram, INK_KV_SCRATCH_ADDR + 512u, 512u);
            FENCE();
            noc0_mcast_all(INK_LOCAL_OUT_ADDR + 0x10000u, INK_LOCAL_OUT_ADDR + 0x10000u, rlog_bytes + 1024u, false);
        });

        // 64 cores (sub < 8 on all 8 banks) compute 1 row each in parallel!
        if (sub < 8u) {
            const uint32_t r = bank * 8u + sub;
            if (r < M) {
                const auto *rlog_base = (const float *)(INK_LOCAL_OUT_ADDR + 0x10000u);
                const auto *rb = (const float *)(INK_LOCAL_OUT_ADDR + 0x10000u + rlog_bytes);
                const auto *f2 = (const float *)(INK_LOCAL_OUT_ADDR + 0x10000u + rlog_bytes + 512u);
                const uint32_t xp = (r >= 32u) ? 1u : 0u;
                const uint32_t rl = (r >= 32u) ? (r - 32u) : r;
                float scores[INK_NUM_EXPERTS], key[INK_NUM_EXPERTS];
                for (uint32_t b = 0u; b < 8u; ++b) {
                    const float *bp = rlog_base + (b * n_xp + xp) * strip_f32 + rl * 16u;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint32_t e = b * 16u + k;
                        const float s = fast_sigmoidf(bp[k]);
                        scores[e] = s;
                        key[e] = s + rb[e];
                    }
                }
                auto *rt = (RowTop8 *)INK_KV_SCRATCH_ADDR;
                float wsum = 0.0f;
                for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
                    uint32_t best = 0u;
                    float bv = -1e30f;
                    for (uint32_t e = 0u; e < INK_NUM_EXPERTS; ++e) {
                        if (key[e] > bv) { bv = key[e]; best = e; }
                    }
                    key[best] = -1e30f;
                    rt->idx[k] = uint8_t(best);
                    rt->w[k] = scores[best];
                    wsum += scores[best];
                }
                const float inv_ws = gl_rv::fast_rcp(wsum + 1e-20f) * kRouteScale;
                for (uint32_t k = 0u; k < INK_TOP_K; ++k) rt->w[k] *= inv_ws * f2[rt->idx[k]];
                FENCE();
                noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + r * 48u, INK_KV_SCRATCH_ADDR, 48u);
                noc0_wait_writes();
            }
        }

        // Core 0 aggregates the M RowTop8 results with O(128) bucket sort and mcasts MtMoeSched!
        sync_chip_then_root([&]() {
            const auto *f13 = (const float *)(INK_KV_SCRATCH_ADDR + 512u);
            const auto *rt_all = (const RowTop8 *)INK_REDUCE_BUF_ADDR;
            uint8_t cnt[INK_NUM_EXPERTS]{};
            for (uint32_t r = 0u; r < M; ++r)
                for (uint32_t k = 0u; k < INK_TOP_K; ++k) cnt[rt_all[r].idx[k]]++;

            // O(128) linked-list bucket sort by cnt[e] in 1..M
            uint8_t head[65], next_e[INK_NUM_EXPERTS];
            for (uint32_t c_i = 0u; c_i <= M; ++c_i) head[c_i] = 0xFFu;
            for (uint32_t e = INK_NUM_EXPERTS; e-- > 0u; ) {
                const uint8_t ce = cnt[e];
                if (ce > 0u) { next_e[e] = head[ce]; head[ce] = uint8_t(e); }
            }

            auto *sc = (MtMoeSched *)(INK_AUX_L1_ADDR + 32768u);
            uint32_t na = 0u, cur_off = 0u;
            uint16_t e_pos[INK_NUM_EXPERTS];
            for (uint32_t tc = 1u; tc <= M; ++tc) {
                for (uint8_t e = head[tc]; e != 0xFFu; e = next_e[e]) {
                    e_pos[e] = uint16_t(cur_off);
                    uint32_t rem = cnt[e];
                    while (rem > 0u) {
                        const uint32_t chunk = (rem > 32u) ? 32u : rem;
                        sc->exp_id[na] = e;
                        sc->exp_cnt[na] = uint8_t(chunk);
                        sc->exp_off[na] = uint16_t(cur_off);
                        sc->exp_f13[na] = f13[e];
                        cur_off += chunk;
                        rem -= chunk;
                        ++na;
                    }
                }
            }
            sc->n_act = na;
            for (uint32_t r = 0u; r < M; ++r) {
                for (uint32_t k = 0u; k < INK_TOP_K; ++k) {
                    const uint32_t e = rt_all[r].idx[k];
                    const uint32_t p = e_pos[e]++;
                    sc->row_list[p] = uint8_t(r);
                    sc->row_w[p] = rt_all[r].w[k];
                }
            }
            FENCE();
            noc0_mcast_all(INK_AUX_L1_ADDR + 32768u, INK_AUX_L1_ADDR + 32768u, (sizeof(MtMoeSched) + 15u) & ~15u);
        });

        // 10. Zero-Copy 15-Core Batched Expert-Grouped MoE with Async NCRISC Pre-Gather!
        const auto *sc = (const MtMoeSched *)(INK_AUX_L1_ADDR + 32768u);
        for (uint32_t r = 0u; r < M; ++r)
            for (uint32_t i = 0u; i < n_el; ++i) st.tmp0[r][i] = 0.0f;

        constexpr uint32_t kExpActL1    = INK_LOCAL_OUT_ADDR + 0x08000u; // 96 KiB on Core 0 (5 rgs = 92,160 B <= 96 KiB kMtExpX64!)
        const uint32_t kExpXBuf         = (n_xp == 2u) ? kMtExpX64 : (INK_X_ACT_ADDR + 0x24000u);
        constexpr uint32_t kNcGatherBuf = INK_KV_SCRATCH_ADDR + 4096u;   // 52 KiB free during 10a+10b (fits rg_e=1 36 KiB!)

        // Helper to compute batch parameters starting at a0
        auto plan_batch = [&](uint32_t start_a, uint32_t &n_b, uint32_t &tot_rg,
                              uint32_t b_rg[6], uint32_t b_R[6], uint32_t b_off_bytes[6]) {
            n_b = 0u; tot_rg = 0u;
            while (start_a + n_b < sc->n_act && n_b < 5u) {
                const uint32_t cnt = sc->exp_cnt[start_a + n_b];
                const uint32_t rg_e = (cnt + 7u) >> 3;
                if (n_b > 0u && (tot_rg + rg_e > 5u || rg_e != b_rg[0])) break;
                b_rg[n_b] = rg_e;
                b_R[n_b] = rg_e * 8u;
                b_off_bytes[n_b] = tot_rg * (72u * 8u * 32u);
                tot_rg += rg_e;
                ++n_b;
            }
        };

        // Non-straddling core -> (bi, p0, pn) assignment: EVERY core handles pairs of ONE single expert for ALL nb=1..5!
        auto mt_exp_pair_range = [&](uint32_t nb, uint32_t &out_bi, uint32_t &out_p0, uint32_t &out_pn) {
            const uint32_t base_c = bw / nb;
            const uint32_t rem_c = bw - base_c * nb;
            const uint32_t cut = (nb - rem_c) * base_c;
            uint32_t lsub, lcnt;
            if (sub < cut) {
                out_bi = sub / base_c;
                lsub = sub - out_bi * base_c;
                lcnt = base_c;
            } else {
                const uint32_t rel = sub - cut;
                out_bi = (nb - rem_c) + rel / (base_c + 1u);
                lsub = rel % (base_c + 1u);
                lcnt = base_c + 1u;
            }
            out_p0 = strip_range_start(9u, lsub, lcnt);
            out_pn = strip_range_count(9u, lsub, lcnt);
        };

        // Helper to kick off NCRISC async gather for a batch into kNcGatherBuf whenever rg_e == 1 < rg_p (ZERO straddling!)
        uint32_t nc_seq = mb().nc_go;
        bool nc_inflight = false;
        auto launch_nc_gather = [&](uint32_t batch_a0, uint32_t batch_nb, const uint32_t b_rg[6], const uint32_t b_R[6]) -> bool {
            uint32_t bi0 = 0u, p0 = 0u, pn = 0u;
            mt_exp_pair_range(batch_nb, bi0, p0, pn);
            if (pn == 0u || b_rg[bi0] != 1u || (rg_p <= 1u && n_xp == 1u)) return false;
            const uint32_t ai0 = batch_a0 + bi0;
            const uint32_t cnt0 = sc->exp_cnt[ai0];
            const uint32_t off0 = sc->exp_off[ai0];
            volatile InkMailbox &m = mb();
            m.nc_cmd = INK_NCCMD_GATHER_X;
            m.nc_src = INK_X_ACT_ADDR;
            m.nc_dst = kNcGatherBuf;
            m.nc_cnt = cnt0;
            m.nc_src_stride_u32 = R_p * 8u;
            m.nc_dst_stride_u32 = b_R[bi0] * 8u;
            m.nc_k_tiles = INK_DIM_STRIPS;
            for (uint32_t j = 0u; j < cnt0; ++j) {
                const uint32_t r = sc->row_list[off0 + j];
                m.nc_row_off[j] = (r < 32u) ? (r * 8u) : (36864u + (r - 32u) * 8u);
            }
            FENCE();
            m.nc_go = ++nc_seq;
            FENCE();
            return true;
        };

        // Pre-plan first batch and kick off NCRISC gather immediately!
        uint32_t cur_nb = 0u, cur_tot_rg = 0u;
        uint32_t b_rg[6], b_R[6], b_off_bytes[6];
        if (sc->n_act > 0u) {
            plan_batch(0u, cur_nb, cur_tot_rg, b_rg, b_R, b_off_bytes);
            nc_inflight = launch_nc_gather(0u, cur_nb, b_rg, b_R);
        }

        for (uint32_t a0 = 0u; a0 < sc->n_act; ) {
            const uint32_t n_b = cur_nb;
            const uint32_t tot_rg = cur_tot_rg;
            const uint32_t t_e0 = wall_clock();

            // 10a. Wait for NCRISC pre-gathered X (or 5-RISC gather for rg_e=2) -> ZERO straddling across all nb=1..5!
            uint32_t bi0 = 0u, p0 = 0u, epn = 0u;
            mt_exp_pair_range(n_b, bi0, p0, epn);
            if (epn > 0u) {
                uint32_t use_rg = rg_p;
                uint32_t use_x = INK_X_ACT_ADDR;
                uint32_t w_rb_gu = w_rb;
                uint32_t w_rc_gu = w_rc;
                bool gathered = false;
                if (nc_inflight) {
                    while (mb().nc_done != nc_seq) { FENCE(); }
                    FENCE();
                    nc_inflight = false;
                    use_rg = 1u;
                    use_x = kNcGatherBuf;
                    gathered = true;
                } else if (b_rg[bi0] == 2u && (rg_p > 2u || n_xp == 2u)) {
                    const uint32_t ai0 = a0 + bi0;
                    const uint32_t cnt0 = sc->exp_cnt[ai0];
                    const uint32_t off0 = sc->exp_off[ai0];
                    auto *r_map = (uint32_t *)(INK_AUX_L1_ADDR + 37376u);
                    for (uint32_t j = 0u; j < cnt0; ++j) {
                        const uint32_t r = sc->row_list[off0 + j];
                        r_map[j] = (r < 32u) ? (r * 8u) : (36864u + (r - 32u) * 8u);
                    }
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_UNORM;
                    m.num_rows = 5u;
                    m.x_act_addr = INK_X_ACT_ADDR;
                    m.out_base_l1 = kExpXBuf;
                    m.vec_src0 = INK_AUX_L1_ADDR + 37376u;
                    m.num_strips = cnt0;
                    m.num_sub = 1u;
                    m.w_base_l1 = R_p * 8u;
                    m.k_tiles = b_R[bi0] * 8u;
                    run_ink_cpu_par();
                    use_rg = 2u;
                    use_x = kExpXBuf;
                    gathered = true;
                }
                const uint32_t ai = a0 + bi0;
                const uint32_t e = sc->exp_id[ai];
                const uint32_t ebase = ld.moe_gu_dram + e * ld.moe_gu_exp_stride;
                uint32_t gu_addrs[32];
                for (uint32_t i = 0u; i < epn; ++i) {
                    const uint32_t pair = p0 + i;
                    gu_addrs[i * 2u + 0u] = ebase + (pair * 2u + 0u) * (INK_DIM * 9u);
                    gu_addrs[i * 2u + 1u] = ebase + (pair * 2u + 1u) * (INK_DIM * 9u);
                }
                const uint32_t gu_xpn = gathered ? 1u : n_xp;
                run_mvmul_mt_list(c.dram_noc0, gu_addrs, epn * 2u, INK_DIM / 16u, INK_WFMT_BFP4_NT, use_rg,
                                  use_x, INK_LOCAL_OUT_ADDR, 0u, gu_xpn, gathered ? nullptr : xp_dim, w_rb_gu, w_rc_gu);
                const uint32_t use_sf = use_rg * 8u * 16u;
                auto *swi_tasks = (uint32_t *)(INK_AUX_L1_ADDR + 37504u);
                const uint32_t cnt = sc->exp_cnt[ai];
                const uint32_t base_off = sc->exp_off[ai];
                const uint32_t gmode = gathered ? 1u : ((gu_xpn == 2u) ? 2u : 0u);
                const uint32_t f13_b = gl_rv::f32_bits(sc->exp_f13[ai]);
                for (uint32_t i = 0u; i < epn; ++i) {
                    uint32_t *tk = swi_tasks + i * 8u;
                    tk[0] = INK_LOCAL_OUT_ADDR + (i * 2u + 0u) * use_sf * 4u;
                    tk[1] = INK_LOCAL_OUT_ADDR + (i * 2u + 1u) * use_sf * 4u;
                    tk[2] = INK_KV_SCRATCH_ADDR + i * 1024u;
                    tk[3] = (uint32_t)&sc->row_list[base_off];
                    tk[4] = cnt;
                    tk[5] = b_R[bi0];
                    tk[6] = f13_b;
                    tk[7] = gmode;
                }
                {
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_SWIGLU;
                    m.x_act_addr = INK_AUX_L1_ADDR + 37504u;
                    m.num_strips = epn;
                    m.num_sub = epn * cnt;
                    m.k_tiles = epn * 2u * use_sf;
                    run_ink_cpu_par();
                }
                const uint32_t tb_e = b_R[bi0] * 32u;
                for (uint32_t i = 0u; i < epn; ++i) {
                    const uint32_t g_strip = (p0 + i) * 8u + bank;
                    noc0_write_nb(c.core0_noc0, kExpActL1 + b_off_bytes[bi0] + g_strip * tb_e,
                                  INK_KV_SCRATCH_ADDR + i * 1024u, tb_e);
                }
                noc0_wait_writes();
            }
            const uint32_t tot_act_bytes = tot_rg * (72u * 8u * 32u);
            sync_chip_then_root([&]() { noc0_mcast_all(kExpXBuf, kExpActL1, tot_act_bytes, true); });
            cyc_gu += wall_clock() - t_e0;

            const uint32_t next_a0 = a0 + n_b;
            uint32_t next_nb = 0u, next_tot_rg = 0u;
            uint32_t next_rg[6], next_R[6], next_off[6];
            if (next_a0 < sc->n_act) {
                plan_batch(next_a0, next_nb, next_tot_rg, next_rg, next_R, next_off);
                nc_inflight = launch_nc_gather(next_a0, next_nb, next_rg, next_R);
            }

            const uint32_t t_d0 = wall_clock();
            const uint32_t my_exp_x = kExpXBuf;
            bool same_rg = true;
            for (uint32_t bi = 1u; bi < n_b; ++bi) if (b_rg[bi] != b_rg[0]) { same_rg = false; break; }
            if (same_rg && (n_b * dsn * b_R[0] * 64u) <= 32768u) {
                uint32_t dn_addrs[16];
                auto *x_blk_l1 = (uint32_t *)(INK_AUX_L1_ADDR + 37376u);
                for (uint32_t bi = 0u; bi < n_b; ++bi) {
                    const uint32_t e = sc->exp_id[a0 + bi];
                    const uint32_t ebase = ld.moe_dn_dram + e * ld.moe_dn_exp_stride;
                    for (uint32_t s = 0u; s < dsn; ++s) {
                        dn_addrs[bi * dsn + s] = ebase + (ds0 + s) * (INK_MOE_INTER * 9u);
                    }
                    x_blk_l1[bi] = my_exp_x + b_off_bytes[bi];
                }
                FENCE();
                run_mvmul_mt_list(c.dram_noc0, dn_addrs, n_b * dsn, INK_MOE_INTER / 16u, INK_WFMT_BFP4_NT, b_rg[0],
                                  my_exp_x, INK_LOCAL_OUT_ADDR, INK_AUX_L1_ADDR + 37376u, 0u, nullptr,
                                  w_rb, w_rc, dsn);
                const uint32_t sf_e = b_R[0] * 16u;
                auto *dn_tasks = (uint32_t *)(INK_AUX_L1_ADDR + 37504u);
                for (uint32_t bi = 0u; bi < n_b; ++bi) {
                    const uint32_t ai = a0 + bi;
                    const uint32_t base_off = sc->exp_off[ai];
                    uint32_t *tk = dn_tasks + bi * 4u;
                    tk[0] = INK_LOCAL_OUT_ADDR + bi * dsn * sf_e * 4u;
                    tk[1] = (uint32_t)&sc->row_list[base_off];
                    tk[2] = (uint32_t)&sc->row_w[base_off];
                    tk[3] = sc->exp_cnt[ai];
                }
                {
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_DN_ACC;
                    m.w_base_l1 = INK_AUX_L1_ADDR + 37504u;
                    m.out_base_l1 = (uint32_t)&st.tmp0[0][0];
                    m.num_strips = n_b;
                    m.num_sub = dsn;
                    m.k_tiles = sf_e;
                    run_ink_cpu_par();
                }
            } else {
                for (uint32_t bi = 0u; bi < n_b; ++bi) {
                    const uint32_t ai = a0 + bi;
                    const uint32_t e = sc->exp_id[ai];
                    const uint32_t cnt = sc->exp_cnt[ai];
                    const uint32_t base_off = sc->exp_off[ai];
                    const uint32_t rg_e = b_rg[bi];
                    const uint32_t sf_e = b_R[bi] * 16u;
                    run_mvmul_mt_range(c.dram_noc0, ld.moe_dn_dram + e * ld.moe_dn_exp_stride, ds0, ds0 + dsn,
                                       INK_MOE_INTER / 16u, INK_MOE_INTER * 9u, INK_WFMT_BFP4_NT, rg_e,
                                       my_exp_x + b_off_bytes[bi], INK_LOCAL_OUT_ADDR, 0u, 0u, nullptr, w_rb, w_rc);
                    auto *dn_tk = (uint32_t *)(INK_AUX_L1_ADDR + 37504u);
                    dn_tk[0] = INK_LOCAL_OUT_ADDR;
                    dn_tk[1] = (uint32_t)&sc->row_list[base_off];
                    dn_tk[2] = (uint32_t)&sc->row_w[base_off];
                    dn_tk[3] = cnt;
                    volatile InkMailbox &m = mb();
                    m.vec_mode = INK_CPU_MT_DN_ACC;
                    m.w_base_l1 = INK_AUX_L1_ADDR + 37504u;
                    m.out_base_l1 = (uint32_t)&st.tmp0[0][0];
                    m.num_strips = 1u;
                    m.num_sub = dsn;
                    m.k_tiles = sf_e;
                    run_ink_cpu_par();
                }
            }
            cyc_dn += wall_clock() - t_d0;
            a0 = next_a0;
            cur_nb = next_nb;
            cur_tot_rg = next_tot_rg;
            for (uint32_t i = 0u; i < next_nb; ++i) {
                b_rg[i] = next_rg[i]; b_R[i] = next_R[i]; b_off_bytes[i] = next_off[i];
            }
        }

        const uint32_t t_g2 = wall_clock();
        // 11. Post-MLP ShortConv (overlapped DRAM write!) + Residual -> st.h[M][n_el]
        uint32_t mlp_wr = 0u;
        mt_hidden_sconv(st.tmp0, st.tmp1, ld.mlp_sconv_dram, app * 2u + 1u, desc.slot_id, desc.pos, M, group_len, snap_conv, ds0, dsn, &mlp_wr);
        {
            volatile InkMailbox &m = mb();
            m.vec_mode = INK_CPU_MT_UNORM;
            m.num_rows = 4u;
            m.x_act_addr = (uint32_t)&st.block_res[0][0];
            m.w_base_l1 = (uint32_t)&st.tmp1[0][0];
            m.out_base_l1 = (uint32_t)&st.h[0][0];
            m.num_strips = n_el;
            m.num_sub = M;
            run_ink_cpu_par();
        }
        noc1_wait_writes(mlp_wr);

        if (is_full) ++full_slot; else ++swa_slot;
        cyc_glue += wall_clock() - t_g2;
    }

    // ---- Final BlockAttentionResidual + Final RMSNorm + Optional Tap 3 Capture + LM Head ----
    const uint32_t t_l0 = wall_clock();
    if ((flags & 2u) == 0u || capture_taps) {
        mt_block_res(c.output_res_q_dram, 1u, nb_bs, st.h, st.tmp0, nullptr, nullptr, M, ds0, dsn, d_cold);
        if (capture_taps) {
            auto *lssq = (float *)(INK_KV_SCRATCH_ADDR + 4864u);
            auto *gssq = (float *)(INK_KV_SCRATCH_ADDR + 5120u);
            for (uint32_t r = 0u; r < M; ++r) {
                float s = 0.0f;
                for (uint32_t i = 0u; i < n_el; ++i) s += st.tmp0[r][i] * st.tmp0[r][i];
                lssq[r] = s;
            }
            const uint32_t ds0_al = ds0 & ~1u;
            const uint32_t al_off = (ds0 & 1u) * 16u;
            const uint32_t rd_bytes = (((ds0 + dsn - ds0_al) * 32u) + 63u) & ~63u;
            auto *nw_bf16 = (uint16_t *)(INK_AUX_L1_ADDR + 36864u) + al_off;
            noc0_read_fast(c.dram_noc0, c.final_norm_dram + ds0_al * 32u, INK_AUX_L1_ADDR + 36864u, rd_bytes);
            float nw[32];
            for (uint32_t i = 0u; i < n_el; ++i) nw[i] = bf16_to_f32(nw_bf16[i]);
            mt_allreduce_sum_f32(lssq, gssq, M);
            for (uint32_t r = 0u; r < M; ++r) {
                const float inv = gl_rv::fast_rsqrt(gssq[r] * kInvDim + kRmsEps);
                for (uint32_t i = 0u; i < n_el; ++i) st.tmp1[r][i] = st.tmp0[r][i] * inv * nw[i];
            }
            save_mtp_tap(3u, st.tmp1);
        }
    }
    if ((flags & 2u) == 0u) {
        const bool all_rows = (desc.lmh_row_mask == 0u);
        uint32_t single_row = 0xFFFFFFFFu;
        uint32_t mask_cnt = all_rows ? M : 0u;
        if (!all_rows) {
            for (uint32_t r = 0u; r < M && r < 32u; ++r) {
                if (desc.lmh_row_mask & (1u << r)) { single_row = r; ++mask_cnt; }
            }
        }

        if (mask_cnt == 1u) {
            sharded_rmsnorm_and_mcast_x(st.tmp0[single_row], c.final_norm_dram, ds0, dsn);
            const uint32_t ls0 = strip_range_start(INK_VOCAB_SPB, sub, bw);
            const uint32_t lsn = strip_range_count(INK_VOCAB_SPB, sub, bw);
            float best_val = -1e30f;
            uint32_t best_id = 0u;
            for (uint32_t off = 0u; off < lsn; off += 64u) {
                const uint32_t cnt = (lsn - off < 64u) ? (lsn - off) : 64u;
                run_mvmul_range(c.dram_noc0, c.lmhead_dram, ls0 + off, ls0 + off + cnt,
                                INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, 1u);
                const auto *lo = (const float *)INK_LOCAL_OUT_ADDR;
                auto *sc_out = (float *)(INK_LOCAL_OUT_ADDR + 0x10000u);
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint32_t g_strip = (ls0 + off + i) * 8u + bank;
                    const uint32_t tok_base = g_strip * 16u;
                    for (uint32_t d = 0u; d < 16u; ++d) {
                        const uint32_t tid = tok_base + d;
                        float v = -1e30f;
                        if (tid < INK_VOCAB_UNPADDED) {
                            v = 30.0f * fast_tanhf(lo[i * 16u + d] * (1.0f / 30.0f));
                            if (v > best_val) { best_val = v; best_id = tid; }
                        }
                        if (flags & 1u) sc_out[d] = v;
                    }
                    if (flags & 1u) {
                        FENCE();
                        noc1_write_sync(c.dram_ch_noc1[0], c.scratch_dram_addr + INK_DSCR_LOGITS + g_strip * 64u,
                                        INK_LOCAL_OUT_ADDR + 0x10000u, 64u, sub & 3u);
                    }
                }
            }
            // Reduce 1 argmax across 120 cores
            auto *pair = (uint32_t *)(INK_REDUCE_BUF_ADDR + 1024u);
            pair[0] = best_id; pair[1] = gl_rv::f32_bits(best_val); pair[2] = 0u; pair[3] = 0u;
            FENCE();
            if (sub > 0u) {
                noc0_write_nb(c.all_coords[bank], INK_REDUCE_BUF_ADDR + sub * 16u, INK_REDUCE_BUF_ADDR + 1024u, 16u);
                noc0_wait_writes();
            } else {
                auto *dst = (uint32_t *)INK_REDUCE_BUF_ADDR;
                dst[0] = best_id; dst[1] = gl_rv::f32_bits(best_val);
            }
            sync_chip_bank_reduce(
                [&]() {
                    auto *rb = (uint32_t *)INK_REDUCE_BUF_ADDR;
                    uint32_t bid = rb[0]; float bv = gl_rv::bits_f32(rb[1]);
                    for (uint32_t s = 1u; s < bw; ++s) {
                        const uint32_t sid = rb[s * 4u]; const float sv = gl_rv::bits_f32(rb[s * 4u + 1u]);
                        if (sv > bv) { bv = sv; bid = sid; }
                    }
                    rb[0] = bid; rb[1] = gl_rv::f32_bits(bv);
                    if (c.core_rank > 0u) {
                        FENCE();
                        noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + 512u + bank * 16u, INK_REDUCE_BUF_ADDR, 16u);
                        noc0_wait_writes();
                    } else { rb[128u] = bid; rb[129u] = gl_rv::f32_bits(bv); }
                },
                [&]() {
                    const auto *rb = (const uint32_t *)(INK_REDUCE_BUF_ADDR + 512u);
                    uint32_t bid = rb[0]; float bv = gl_rv::bits_f32(rb[1]);
                    for (uint32_t b = 1u; b < 8u; ++b) {
                        const uint32_t sid = rb[b * 4u]; const float sv = gl_rv::bits_f32(rb[b * 4u + 1u]);
                        if (sv > bv) { bv = sv; bid = sid; }
                    }
                    desc.argmax_id[single_row] = bid;
                    desc.argmax_val[single_row] = bv;
                });
        } else {
            // Multi-row MVMUL_MT LM head across all M<=64 rows simultaneously (1 or 2 passes, 1x weight read!)
            mt_rmsnorm_and_mcast_x(st.tmp0, c.final_norm_dram, M, R_p, ds0, dsn);
            const uint32_t ls0 = strip_range_start(INK_VOCAB_SPB, sub, bw);
            const uint32_t lsn = strip_range_count(INK_VOCAB_SPB, sub, bw);
            auto *best_val = (float *)(INK_KV_SCRATCH_ADDR + 1024u);
            auto *best_id = (uint32_t *)(INK_KV_SCRATCH_ADDR + 1280u);
            for (uint32_t r = 0u; r < M; ++r) { best_val[r] = -1e30f; best_id[r] = 0u; }

            // Chunks of 8 strips (8 * 2 * 32 * 64 B = 32 KiB <= 128 KiB)
            for (uint32_t off = 0u; off < lsn; off += 8u) {
                const uint32_t cnt = (lsn - off < 8u) ? (lsn - off) : 8u;
                run_mvmul_mt_range(c.dram_noc0, c.lmhead_dram, ls0 + off, ls0 + off + cnt,
                                   INK_DIM / 16u, INK_DIM * 17u, INK_WFMT_BFP8, rg_p,
                                   INK_X_ACT_ADDR, INK_LOCAL_OUT_ADDR, 0u, n_xp, xp_dim, w_rb, w_rc);
                const auto *lo = (const float *)INK_LOCAL_OUT_ADDR;
                for (uint32_t xp = 0u; xp < n_xp; ++xp) {
                    const uint32_t r0 = xp * 32u;
                    const uint32_t mp = (M - r0 > 32u) ? 32u : (M - r0);
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint32_t g_strip = (ls0 + off + i) * 8u + bank;
                        const uint32_t tok_base = g_strip * 16u;
                        for (uint32_t r = 0u; r < mp; ++r) {
                            const float *rp = lo + (xp * cnt + i) * strip_f32 + r * 16u;
                            for (uint32_t d = 0u; d < 16u; ++d) {
                                const uint32_t tid = tok_base + d;
                                if (tid < INK_VOCAB_UNPADDED) {
                                    const float v = rp[d];
                                    if (v > best_val[r0 + r]) { best_val[r0 + r] = v; best_id[r0 + r] = tid; }
                                }
                            }
                        }
                    }
                }
            }
            // Reduce M<=64 argmax pairs across 120 cores (each core has <= 64*8 = 512 B; 15*512 = 7680 B <= 8192 B!)
            auto *loc = (uint32_t *)(INK_KV_SCRATCH_ADDR);
            for (uint32_t r = 0u; r < M; ++r) { loc[r * 2u] = best_id[r]; loc[r * 2u + 1u] = gl_rv::f32_bits(best_val[r]); }
            FENCE();
            const uint32_t pbytes = ((M * 8u) + 15u) & ~15u;
            if (sub > 0u) {
                noc0_write_nb(c.all_coords[bank], INK_REDUCE_BUF_ADDR + sub * 512u, INK_KV_SCRATCH_ADDR, pbytes);
                noc0_wait_writes();
            } else {
                copy_u32(INK_REDUCE_BUF_ADDR, INK_KV_SCRATCH_ADDR, pbytes >> 2);
            }
            sync_chip_bank_reduce(
                [&]() {
                    auto *rb = (uint32_t *)INK_REDUCE_BUF_ADDR;
                    for (uint32_t r = 0u; r < M; ++r) {
                        uint32_t bid = rb[r * 2u]; float bv = gl_rv::bits_f32(rb[r * 2u + 1u]);
                        for (uint32_t s = 1u; s < bw; ++s) {
                            const uint32_t sid = rb[s * 128u + r * 2u];
                            const float sv = gl_rv::bits_f32(rb[s * 128u + r * 2u + 1u]);
                            if (sv > bv) { bv = sv; bid = sid; }
                        }
                        rb[r * 2u] = bid; rb[r * 2u + 1u] = gl_rv::f32_bits(bv);
                    }
                    if (c.core_rank > 0u) {
                        FENCE();
                        noc0_write_nb(c.core0_noc0, INK_REDUCE_BUF_ADDR + 8192u + bank * 512u, INK_REDUCE_BUF_ADDR, pbytes);
                        noc0_wait_writes();
                    } else {
                        copy_u32(INK_REDUCE_BUF_ADDR + 8192u, INK_REDUCE_BUF_ADDR, pbytes >> 2);
                    }
                },
                [&]() {
                    const auto *rb = (const uint32_t *)(INK_REDUCE_BUF_ADDR + 8192u);
                    for (uint32_t r = 0u; r < M; ++r) {
                        uint32_t bid = rb[r * 2u]; float bv = gl_rv::bits_f32(rb[r * 2u + 1u]);
                        for (uint32_t b = 1u; b < 8u; ++b) {
                            const uint32_t sid = rb[b * 128u + r * 2u];
                            const float sv = gl_rv::bits_f32(rb[b * 128u + r * 2u + 1u]);
                            if (sv > bv) { bv = sv; bid = sid; }
                        }
                        desc.argmax_id[r] = bid;
                        desc.argmax_val[r] = 30.0f * fast_tanhf(bv * (1.0f / 30.0f));
                    }
                });
        }
    }
    cyc_lmh += wall_clock() - t_l0;

    if (c.core_rank == 0u) {
        // Write updated desc (argmax_id/val) back to scratch ch 0!
        memcpy((void *)INK_KV_SCRATCH_ADDR, &desc, sizeof(InkMtDesc));
        FENCE();
        noc1_write_sync(c.dram_ch_noc1[0], c.scratch_dram_addr + INK_DSCR_MT_DESC,
                        INK_KV_SCRATCH_ADDR, sizeof(InkMtDesc), 0u);
        cmd.cycles_total = wall_clock() - cyc_start;
        cmd.cycles_attn = cyc_attn;
        cmd.cycles_moe_gu = cyc_gu;
        cmd.cycles_moe_dn = cyc_dn;
        cmd.cycles_glue = cyc_glue;
        cmd.cycles_lmh = cyc_lmh;
        cmd.cycles_misc = fa_wait;
        cmd.pad1[0] = fa_rep;
        cmd.pad1[1] = fa_fpu;
        cmd.pad1[2] = fa_soft;
    }
}

} // namespace
