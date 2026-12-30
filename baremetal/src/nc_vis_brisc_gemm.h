// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 2D-mcast 64x64 GEMM engine for Stage 6 overlay_vision (BF16 + BFP8, HiFi2/HiFi3/fid_step2,
// O_blk / A_blk / FP32 / fused GELU_tanh A_blk, harvested 10-col & 12-col safe, skinny-N grid folding).
#pragma once

#include "nc_vis_brisc_noc.h"

namespace nc_vis {

static inline bool all_receivers_free(const volatile TtMmSyncWord *words, uint32_t count, uint32_t seq, uint32_t need) {
    for (uint32_t i = 0u; i < count; ++i) {
        if (!mm_reached(words[i].value, seq, need)) {
            return false;
        }
    }
    return true;
}

struct SideSender {
    bool active = false;
    bool is_a = false;
    bool in_oblk = false;
    bool streaming = false;
    uint32_t noc = 0u;
    uint32_t rects[4] = {};
    uint32_t receivers = 0u;
    uint32_t self_idx = 0u;
    uint32_t next_t = 0u;
    uint32_t slot = 0u;
    uint32_t blocks = 0u;
    uint32_t stagger = 0u;
    uint32_t issued = 0u;
    uint32_t landed = 0u;
    uint32_t cast_idx = 0u;
    uint32_t rd_target[8] = {};
};

static void vis_pump_sender(const TtMmDesc &mm, SideSender &s, uint32_t seq, uint32_t total_steps,
                            uint32_t &rd_issued) {
    if (!s.active || s.next_t >= total_steps) {
        return;
    }
    volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
    const uint32_t k_steps = mm_k_steps(mm);
    const uint32_t vc = (s.is_a ? mm.row : mm.col) & 3u;
    if (!s.streaming) {
        const uint32_t need = (s.next_t >= 2u) ? (s.next_t - 1u) : 0u;
        if (need > 0u) {
            const volatile TtMmSyncWord *words = s.is_a ? sync.a_free : sync.w_free;
            if (!all_receivers_free(words, s.receivers, seq, need)) {
                return;
            }
        }
        const MmStep step = mm_step_info(mm, s.next_t);
        s.streaming = true;
        s.blocks = s.is_a ? step.mc : step.nc;
        // Spread all row/col senders uniformly across all 8 DRAM channels (eliminates 12x bank conflict on W13/QKV!)
        if (s.blocks > 1u) {
            const uint32_t global_b0 = s.is_a ? (mm.m_first + step.m0) : (mm.n_first + step.n0);
            const uint32_t want_ch = ((s.is_a ? mm.row : mm.col) * 3u) & 7u;
            s.stagger = ((want_ch - (global_b0 & 7u)) & 7u) % s.blocks;
        } else {
            s.stagger = 0u;
        }
        s.issued = 0u;
        s.landed = 0u;
        s.cast_idx = 0u;
        s.slot = s.next_t & 1u;
    }

    const MmStep step = mm_step_info(mm, s.next_t);
    const uint32_t id_base = s.is_a ? 0u : 8u;
    const uint32_t id_mask = s.is_a ? 7u : 3u;
    const uint32_t block_bytes = s.is_a ? (mm.step_faces * TT_MM_FACE_BYTES) : mm.w_block_bytes;
    const uint32_t l1_base =
        s.is_a ? (mm.a_slots + s.slot * mm.mb * block_bytes) : (mm.w_slots + s.slot * mm.nb * block_bytes);

    // Disjoint NOC0 IDs: A uses 0..7 (up to 6 in-flight; 2 blocks x 4 O_blk chunks when in_oblk), W uses 8..11
    const uint32_t max_inf = s.is_a
                                 ? (s.in_oblk ? 2u : ((block_bytes > 32768u) ? 3u : 6u))
                                 : ((block_bytes > 32768u) ? 3u : 4u);
    const uint32_t k_blocks_tot = mm.k_faces >> 2;
    const uint32_t step_kb = mm.step_faces >> 2;
    while (s.issued < s.blocks && (s.issued - s.landed) < max_inf) {
        const uint32_t bi = s.issued;
        uint32_t idx = bi + s.stagger;
        if (idx >= s.blocks) {
            idx -= s.blocks;
        }
        const uint32_t global_b = s.is_a ? (mm.m_first + step.m0 + idx) : (mm.n_first + step.n0 + idx);
        const uint32_t l1_dst = l1_base + idx * block_bytes;
        const uint32_t id_off = bi & id_mask;
        if (s.in_oblk) {
            // 8-channel O_blk A input: step_kb (<=4) consecutive 8 KiB blocks spread across up to 4 DRAM channels!
            const uint32_t gk0 = step.ks * step_kb;
            const uint32_t row_base = global_b * k_blocks_tot + gk0;
            for (uint32_t dk = 0u; dk < step_kb; ++dk) {
                const uint32_t oidx = row_base + dk;
                noc0_read_chunked(mm.dram_noc0[oidx & 7u], mm.a_dram_base + (oidx >> 3) * 8192u, l1_dst + dk * 8192u,
                                  8192u, id_base + id_off, vc, rd_issued);
            }
        } else {
            const uint32_t ch = global_b & 7u;
            const uint32_t ch_b = global_b >> 3;
            const uint32_t dram_base = s.is_a ? mm.a_dram_base : mm.w_dram_base;
            const uint32_t dram_off = dram_base + (ch_b * k_steps + step.ks) * block_bytes;
            noc0_read_chunked(mm.dram_noc0[ch], dram_off, l1_dst, block_bytes, id_base + id_off, vc, rd_issued);
        }
        s.rd_target[id_off] = rd_issued;
        ++s.issued;
    }

    while (s.landed < s.issued) {
        const uint32_t ls = s.landed & id_mask;
        if ((int32_t)(PHYS_RD32(kNoc0RdResp) - s.rd_target[ls]) < 0 || !noc_id_idle(kNoc0, id_base + ls)) {
            break;
        }
        ++s.landed;
    }

    while (s.cast_idx < s.landed) {
        uint32_t idx = s.cast_idx + s.stagger;
        if (idx >= s.blocks) {
            idx -= s.blocks;
        }
        const uint32_t l1_src = l1_base + idx * block_bytes;
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (s.rects[r]) {
                noc_mcast_chunked(s.noc, s.rects[r], l1_src, block_bytes);
            }
        }
        ++s.cast_idx;
    }

    if (s.cast_idx == s.blocks) {
        const uint32_t ready_val = mm_tag(seq, s.next_t + 1u);
        volatile TtMmSyncWord &flag = s.is_a ? sync.a_flag[s.slot] : sync.w_flag[s.slot];
        volatile TtMmSyncWord &ready = s.is_a ? sync.a_ready : sync.w_ready;
        flag.value = ready_val;
        ready.value = ready_val;
        FENCE();
        const uint32_t ready_addr =
            TT_MM_SYNC_ADDR + (s.is_a ? offsetof(TtMmSync, a_ready) : offsetof(TtMmSync, w_ready));
        const uint32_t flag_addr = TT_MM_SYNC_ADDR +
                                   (s.is_a ? offsetof(TtMmSync, a_flag) : offsetof(TtMmSync, w_flag)) +
                                   s.slot * sizeof(TtMmSyncWord);
        for (uint32_t r = 0u; r < 4u; ++r) {
            if (s.rects[r]) {
                const uint32_t base = s.noc + 3u * NOC_CMD_BUF_OFFSET;
                noc_wait_cmd_all(s.noc);
                PHYS_WR32(base + NOC_TARG_ADDR_LO, flag_addr);
                PHYS_WR32(base + NOC_RET_ADDR_LO, ready_addr);
                PHYS_WR32(base + NOC_RET_ADDR_HI, s.rects[r]);
                PHYS_WR32(base + NOC_AT_LEN_BE, 16u);
                PHYS_WR32(base + NOC_CMD_CTRL, 1u);
            }
        }
        s.streaming = false;
        ++s.next_t;
    }
}

struct OutWriter {
    bool active = false;
    uint32_t m0 = 0u, mc = 0u, n0 = 0u, nc = 0u;
    uint32_t idx = 0u, done_idx = 0u, total = 0u;
    uint32_t base_t = 0u, pace_steps = 0u, next_macro_allow = 0u;
};

static void vis_pump_out_writer(const TtMmDesc &mm, OutWriter &ow, uint32_t seq, uint32_t freed, uint32_t wr_vc,
                                bool flush) {
    if (!ow.active) {
        return;
    }
    while (ow.done_idx < ow.idx && noc_id_idle(kNoc1, 10u + (ow.done_idx & 3u))) {
        ++ow.done_idx;
    }
    uint32_t allow = ow.total;
    if (!flush && ow.pace_steps > 0u) {
        const uint32_t done_steps = (freed > ow.base_t) ? (freed - ow.base_t) : 0u;
        if (done_steps < ow.pace_steps) {
            allow = ((done_steps + 1u) * ow.total + ow.pace_steps - 1u) / ow.pace_steps;
            if (allow > ow.total) {
                allow = ow.total;
            }
        }
    }
    const bool out_ablk = (mm.out_mode & 1u) != 0u;
    const bool out_f32 = (mm.out_mode & 2u) != 0u;
    const uint32_t blk_b = out_f32 ? TT_MM_FP32_BLOCK_BYTES : TT_MM_BF16_BLOCK_BYTES;
    const uint32_t stage_stride = (mm.stages == mm.partials && mm_k_steps(mm) > 1u) ? TT_MM_FP32_BLOCK_BYTES : blk_b;
    const uint32_t j_stagger = (!out_ablk && ow.nc > 1u) ? ((mm.row * 3u) % ow.nc) : 0u;
    while (ow.idx < allow && (ow.idx - ow.done_idx) < 4u) {
        const uint32_t j_raw = ow.idx / ow.mc;
        const uint32_t i = ow.idx - j_raw * ow.mc;
        uint32_t j = j_raw + j_stagger;
        if (j >= ow.nc) {
            j -= ow.nc;
        }
        const uint32_t b = i * mm.nb + j;
        const uint32_t gm = mm.m_first + ow.m0 + i;
        const uint32_t gn = mm.n_first + ow.n0 + j;
        uint32_t ch = 0u;
        uint32_t ch_idx = 0u;
        if (out_ablk) {
            ch = gm & 7u;
            ch_idx = (gm >> 3) * mm.n_blocks + gn;
        } else {
            const uint32_t out_idx = gm * mm.n_blocks + gn;
            ch = out_idx & 7u;
            ch_idx = out_idx >> 3;
        }
        const uint32_t dst_addr = mm.o_dram_base + ch_idx * blk_b;
        const uint32_t src_l1 = mm.stages + b * stage_stride;
        noc_write_async(kNoc1, mm.dram_noc0[ch], dst_addr, src_l1, blk_b, 10u + (ow.idx & 3u), true, ch & 3u);
        ++ow.idx;
    }
    while (ow.done_idx < ow.idx && noc_id_idle(kNoc1, 10u + (ow.done_idx & 3u))) {
        ++ow.done_idx;
    }
    if (ow.done_idx == ow.total) {
        ow.active = false;
        if (ow.next_macro_allow) {
            volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;
            sync.stages_free.value = mm_tag(seq, ow.next_macro_allow);
            FENCE();
        }
    }
}

[[gnu::noinline]] static void run_vis_gemm64(uint32_t a_dram, uint32_t w_dram, uint32_t o_dram, uint32_t m_blocks,
                                             uint32_t n_blocks, uint32_t k_blocks, uint32_t w_format,
                                             uint32_t out_mode, uint32_t vis_flags) {
    const volatile NcDecCfg &c = cfg_ro();
    const uint32_t act_rows = (m_blocks < c.grid_rows) ? m_blocks : c.grid_rows;
    const uint32_t act_cols = (n_blocks < c.grid_cols) ? n_blocks : c.grid_cols;
    uint32_t fold = 1u;
    uint32_t rfold = 1u;
    if (act_cols < c.grid_cols && m_blocks >= 2u * act_rows) {
        const uint32_t max_fold = c.grid_cols / act_cols;
        const uint32_t m_fold = m_blocks / act_rows;
        fold = (max_fold < m_fold) ? max_fold : m_fold;
        if (fold < 1u) {
            fold = 1u;
        }
    } else if (act_rows < c.grid_rows && n_blocks >= 2u * act_cols) {
        const uint32_t max_rfold = c.grid_rows / act_rows;
        const uint32_t n_rfold = n_blocks / act_cols;
        rfold = (max_rfold < n_rfold) ? max_rfold : n_rfold;
        if (rfold < 1u) {
            rfold = 1u;
        }
    }
    const uint32_t used_rows = rfold * act_rows;
    const uint32_t used_cols = fold * act_cols;
    const uint32_t eff_rows = fold * act_rows;
    const uint32_t eff_cols = rfold * act_cols;
    const uint32_t my_r = c.grid_row;
    const uint32_t my_c = c.grid_col;

    ++g_mm_seq;
    if ((g_mm_seq & 0xFFFu) == 0u) {
        ++g_mm_seq;
    }
    const uint32_t seq = g_mm_seq;

    if (my_r < used_rows && my_c < used_cols) {
        const uint32_t k_faces = k_blocks * 4u;
        const uint32_t step_faces = vis_gemm64_step_faces(k_blocks);
        const uint32_t k_steps_est = k_faces / step_faces;
        const bool is_bf16 = (w_format == TT_MM_FMT_BF16);
        const bool fid_step2 = !is_bf16 && ((vis_flags & NC_VIS_FLAG_FID_STEP2) != 0u);
        const bool hifi2 = !is_bf16 && (((vis_flags & NC_VIS_FLAG_HIFI2_GEMM) != 0u) || fid_step2);
        const uint32_t phases = hifi2 ? 2u : 3u;
        const bool in_oblk = (out_mode & NC_VIS_GEMM_IN_OBLK) != 0u;
        const uint32_t eff_out_mode = (out_mode & 0x0Fu) | (fid_step2 ? 8u : 0u);

        const uint32_t w_block_bytes = mm_w_block_bytes(w_format, step_faces);
        const uint32_t a_block_bytes = step_faces * TT_MM_FACE_BYTES;
        const uint32_t partial_blk_b = (k_steps_est > 1u) ? TT_MM_FP32_BLOCK_BYTES : 0u;
        const uint32_t stage_blk_b = ((eff_out_mode & 2u) != 0u) ? TT_MM_FP32_BLOCK_BYTES : TT_MM_BF16_BLOCK_BYTES;

        const uint32_t m_per_row = (m_blocks + eff_rows - 1u) / eff_rows;
        const uint32_t min_m_count = m_blocks / eff_rows;
        const uint32_t n_per_col = (n_blocks + eff_cols - 1u) / eff_cols;
        const uint32_t min_n_count = n_blocks / eff_cols;
        auto l1_end = [&](uint32_t m_b, uint32_t n_b, uint32_t mmac, uint32_t nmac) {
            const uint32_t a_s = TT_MM_DATA_ADDR;
            const uint32_t w_s = a_s + 2u * m_b * a_block_bytes;
            const uint32_t p_s = (w_s + 2u * n_b * w_block_bytes + 63u) & ~63u;
            const uint32_t st_s = p_s + m_b * n_b * partial_blk_b;
            const bool alias_stages = (mmac == 1u && nmac == 1u && partial_blk_b > 0u);
            return st_s + (alias_stages ? 0u : (m_b * n_b * stage_blk_b));
        };
        uint32_t mb = 1u;
        uint32_t nb = 1u;
        uint64_t best_dram = ~uint64_t(0u);
        uint32_t best_macros = ~0u;
        uint32_t best_area = ~0u;
        for (uint32_t m_b = 1u; m_b <= m_per_row; ++m_b) {
            const uint32_t mmac = (m_per_row + m_b - 1u) / m_b;
            if (mmac > 1u && mmac > min_m_count) {
                continue;
            }
            for (uint32_t n_b = 1u; n_b <= n_per_col; ++n_b) {
                const uint32_t nmac = (n_per_col + n_b - 1u) / n_b;
                if (nmac > 1u && (nmac - 1u) * n_b >= min_n_count) {
                    continue;
                }
                if (l1_end(m_b, n_b, mmac, nmac) > 0x157000u) {
                    continue;
                }
                // Account for 4-channel DRAM contention when n_b is 4 on 8-aligned n_per_col (e.g. W13=16, QKV=8)
                const uint32_t w_ch_pen = (nmac > 1u && n_b <= 4u && (n_per_col & 7u) == 0u) ? 2u : 1u;
                const uint64_t dram_cost = uint64_t(nmac) * uint64_t(m_blocks) * uint64_t(a_block_bytes) +
                                           uint64_t(w_ch_pen) * uint64_t(mmac) * uint64_t(n_blocks) *
                                               uint64_t(w_block_bytes);
                const uint32_t macros = mmac * nmac;
                const uint32_t area = m_b * n_b;
                if (dram_cost < best_dram ||
                    (dram_cost == best_dram &&
                     (macros < best_macros || (macros == best_macros && area < best_area)))) {
                    best_dram = dram_cost;
                    best_macros = macros;
                    best_area = area;
                    mb = m_b;
                    nb = n_b;
                }
            }
        }
        const uint32_t m_macros = (m_per_row + mb - 1u) / mb;
        const uint32_t n_macros = (n_per_col + nb - 1u) / nb;
        const uint32_t a_slots = TT_MM_DATA_ADDR;
        const uint32_t w_slots = a_slots + 2u * mb * a_block_bytes;
        const uint32_t partials = (w_slots + 2u * nb * w_block_bytes + 63u) & ~63u;
        const uint32_t stages =
            (m_macros == 1u && n_macros == 1u && partial_blk_b > 0u) ? partials : (partials + mb * nb * partial_blk_b);

        const uint32_t rsub = my_r / act_rows;
        const uint32_t local_r = my_r - rsub * act_rows;
        const uint32_t row_base = rsub * act_rows;
        const uint32_t sub_id = my_c / act_cols;
        const uint32_t local_c = my_c - sub_id * act_cols;
        const uint32_t col_base = sub_id * act_cols;
        const uint32_t eff_r = sub_id * act_rows + local_r;
        const uint32_t eff_c = rsub * act_cols + local_c;

        const uint32_t my_x = c.col_x[my_c];
        const uint32_t my_y = c.row_y[my_r];
        const uint32_t coord = my_x | (my_y << 6);
        const uint32_t a_sender_c = col_base + (local_r % act_cols);
        const uint32_t a_sender = c.col_x[a_sender_c] | (my_y << 6);
        const uint32_t w_sender_r = row_base + ((local_c + (act_rows >> 1)) % act_rows);
        const uint32_t w_sender = my_x | (c.row_y[w_sender_r] << 6);

        TtMmDesc mm{};
        mm.go = seq;
        mm.iters = 1u;
        mm.write_output = 1u;
        mm.row = local_r;
        mm.col = local_c;
        mm.rows = act_rows;
        mm.cols = act_cols;
        mm.self = coord;
        mm.a_sender = a_sender;
        mm.w_sender = w_sender;
        if (a_sender == coord && act_cols > 1u) {
            uint32_t ri = 0u;
            uint32_t run_beg = c.col_x[col_base];
            uint32_t run_end = run_beg;
            for (uint32_t ci = 1u; ci <= act_cols; ++ci) {
                const uint32_t nx = (ci < act_cols) ? c.col_x[col_base + ci] : 0xFFFFu;
                if (ci < act_cols && nx == run_end + 1u) {
                    run_end = nx;
                } else {
                    if (!(run_beg == run_end && run_beg == my_x) && ri < 4u) {
                        mm.a_rects[ri++] = (run_beg << 12) | (my_y << 18) | run_end | (my_y << 6);
                    }
                    run_beg = nx;
                    run_end = nx;
                }
            }
        }
        if (w_sender == coord && act_rows > 1u) {
            mm.w_rect = (my_x << 12) | (c.row_y[row_base + act_rows - 1u] << 18) | my_x | (c.row_y[row_base] << 6);
        }
        mm.cast_reserve = c.is_silicon ? 0u : 0x100u;
        mm.m_blocks = m_blocks;
        mm.n_blocks = n_blocks;
        mm.k_faces = k_faces;
        mm.step_faces = step_faces;
        mm.m_first = mm_split_first(m_blocks, eff_rows, eff_r);
        mm.m_count = mm_split_first(m_blocks, eff_rows, eff_r + 1u) - mm.m_first;
        mm.n_first = mm_split_first(n_blocks, eff_cols, eff_c);
        mm.n_count = mm_split_first(n_blocks, eff_cols, eff_c + 1u) - mm.n_first;
        mm.mb = mb;
        mm.nb = nb;
        mm.m_macros = m_macros;
        mm.n_macros = n_macros;
        mm.w_format = w_format;
        mm.phases = phases;
        mm.w_block_bytes = w_block_bytes;
        mm.a_slots = a_slots;
        mm.w_slots = w_slots;
        mm.partials = partials;
        mm.stages = stages;
        mm.a_dram_base = a_dram;
        mm.w_dram_base = w_dram;
        mm.o_dram_base = o_dram;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            mm.dram_noc0[ch] = c.dram_noc0[ch];
            mm.dram_noc1[ch] = c.dram_noc1[ch];
        }
        mm.out_mode = eff_out_mode;

        {
            const auto *src = (const uint32_t *)&mm;
            auto *dst = (volatile uint32_t *)TT_MM_DESC_ADDR;
            for (uint32_t i = 0u; i < sizeof(TtMmDesc) / 4u; ++i) {
                dst[i] = src[i];
            }
            FENCE();
        }

        const uint32_t wfmt_hw = is_bf16 ? uint32_t(DataFormat::BF16) : uint32_t(DataFormat::BFP8);
        const uint32_t bf16 = uint32_t(DataFormat::BF16);
        ten_cfg(1u, (wfmt_hw << 17) | (bf16 << 21) | (uint32_t(DataFormat::FP32) << 25) | (1u << 29));
        ten_cfg(12u, 64u << 16);
        ten_cfg(18u, 1u);
        ten_cfg(68u, 0u);
        ten_cfg(71u, 0u);
        ten_cfg(112u, (1024u << 16) | 0x10u | bf16);
        ten_cfg(113u, 0x08u);
        ten_cfg(120u, bf16);
        ten_cfg(121u, 0x03u);
        ten_cfg(uint32_t(L1Base::Unpack1), mm.a_slots / 16u - 1u);
        FENCE();

        const uint32_t k_steps = mm_k_steps(mm);
        const uint32_t macros = mm.m_macros * mm.n_macros;
        const uint32_t total_steps = macros * k_steps;
        volatile TtMmSync &sync = *(volatile TtMmSync *)TT_MM_SYNC_ADDR;

        noc_mcast_setup(kNoc0, mm.cast_reserve);
        noc_mcast_setup(kNoc1, mm.cast_reserve);

        SideSender a_send{};
        a_send.active = (mm.a_sender == mm.self);
        a_send.is_a = true;
        a_send.in_oblk = in_oblk;
        a_send.noc = kNoc0;
        for (uint32_t r = 0u; r < 4u; ++r) {
            a_send.rects[r] = mm.a_rects[r];
        }
        a_send.receivers = mm.cols;
        a_send.self_idx = mm.col;

        SideSender w_send{};
        w_send.active = (mm.w_sender == mm.self);
        w_send.is_a = false;
        w_send.noc = kNoc1;
        w_send.rects[0] = mm.w_rect;
        w_send.receivers = mm.rows;
        w_send.self_idx = mm.row;

        volatile uint32_t *unpacked_gpr = (volatile uint32_t *)(TENSIX_REGFILE_BASE + TT_MM_UNPACKED_GPR * 4u);
        *unpacked_gpr = TT_MM_SEQ_MASK;
        sync.stages_free.value = mm_tag(seq, 1u);
        FENCE();

        uint32_t freed = 0u;
        uint32_t rd_issued = PHYS_RD32(kNoc0RdResp);
        const uint32_t wr_vc = (mm.row + mm.col) & 3u;
        OutWriter ow{};

        // Check whether all non-last macros have >= 2 output blocks (so all 5 TRISC semaphores return to exact
        // initial counts {EMPTY=2, others=0} and all macros can run in ONE continuous TRISC launch with ZERO barrier!).
        bool continuous_macros = (macros == 1u);
        if (!continuous_macros) {
            continuous_macros = true;
            for (uint32_t m = 0u; m + 1u < macros; ++m) {
                const MmStep st = mm_step_info(mm, m * k_steps);
                if (st.mc * st.nc < 2u) {
                    continuous_macros = false;
                    break;
                }
            }
        }

        auto pump_freed = [&]() {
            const uint32_t u = *unpacked_gpr & TT_MM_SEQ_MASK;
            if (u != TT_MM_SEQ_MASK && u >= freed) {
                freed = u + 1u;
                const uint32_t free_val = mm_tag(seq, freed);
                if (a_send.active) {
                    sync.a_free[mm.col].value = free_val;
                } else {
                    sync.free_scratch[0].value = free_val;
                    FENCE();
                    noc_write_async(kNoc0, mm.a_sender,
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, a_free) + mm.col * sizeof(TtMmSyncWord),
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, free_scratch), 16u, 15u, false, wr_vc);
                }
                if (w_send.active) {
                    sync.w_free[mm.row].value = free_val;
                } else {
                    sync.free_scratch[1].value = free_val;
                    FENCE();
                    noc_write_async(kNoc1, mm.w_sender,
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, w_free) + mm.row * sizeof(TtMmSyncWord),
                                    TT_MM_SYNC_ADDR + offsetof(TtMmSync, free_scratch) + sizeof(TtMmSyncWord), 16u, 9u,
                                    false, wr_vc);
                }
            }
        };

        if (continuous_macros) {
            volatile NcVisTriscDesc &vd = vis_desc();
            vd.out_ready = 0u;
            FENCE();

            const uint32_t s_init = trisc_issue(0u, TT_MM_TRISC_MACRO_INIT);
            trisc_wait(0u, s_init);

            const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_RUN, seq, 0u, total_steps, 0u);
            const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_RUN, seq, 0u, total_steps, 0u);
            const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_RUN, seq, 0u, total_steps, 0u);

            uint32_t out_macro = 0u;
            auto maybe_start_ow = [&]() {
                if (!ow.active && out_macro < macros && mm_reached(vd.out_ready, seq, out_macro + 1u)) {
                    const uint32_t mt0 = out_macro * k_steps;
                    const MmStep step = mm_step_info(mm, mt0);
                    ow.active = true;
                    ow.m0 = step.m0;
                    ow.mc = step.mc;
                    ow.n0 = step.n0;
                    ow.nc = step.nc;
                    ow.idx = 0u;
                    ow.done_idx = 0u;
                    ow.total = step.mc * step.nc;
                    ow.base_t = mt0 + k_steps;
                    ow.pace_steps = (out_macro + 1u < macros && k_steps > 2u) ? (k_steps - 2u) : 0u;
                    ow.next_macro_allow = (out_macro + 1u < macros) ? (out_macro + 2u) : 0u;
                    ++out_macro;
                }
            };

            while (freed < total_steps) {
                vis_pump_sender(mm, a_send, seq, total_steps, rd_issued);
                vis_pump_sender(mm, w_send, seq, total_steps, rd_issued);
                maybe_start_ow();
                vis_pump_out_writer(mm, ow, seq, freed, wr_vc, false);
                pump_freed();
            }

            volatile TtMmTriscMailbox &m0 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(0u);
            volatile TtMmTriscMailbox &m1 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(1u);
            volatile TtMmTriscMailbox &m2 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(2u);
            while (m0.done != s0 || m1.done != s1 || m2.done != s2) {
                vis_pump_sender(mm, a_send, seq, total_steps, rd_issued);
                vis_pump_sender(mm, w_send, seq, total_steps, rd_issued);
                maybe_start_ow();
                vis_pump_out_writer(mm, ow, seq, freed, wr_vc, true);
                FENCE();
            }
            while (out_macro < macros || ow.active) {
                maybe_start_ow();
                vis_pump_out_writer(mm, ow, seq, freed, wr_vc, true);
            }
        } else {
            for (uint32_t macro = 0u; macro < macros; ++macro) {
                const uint32_t t0 = macro * k_steps;
                const uint32_t t1 = t0 + k_steps;

                const uint32_t s_init = trisc_issue(0u, TT_MM_TRISC_MACRO_INIT);
                trisc_wait(0u, s_init);

                const uint32_t s0 = trisc_issue(0u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);
                const uint32_t s1 = trisc_issue(1u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);
                const uint32_t s2 = trisc_issue(2u, TT_MM_TRISC_RUN, seq, t0, t1, 0u);

                while (freed < t1) {
                    vis_pump_sender(mm, a_send, seq, total_steps, rd_issued);
                    vis_pump_sender(mm, w_send, seq, total_steps, rd_issued);
                    vis_pump_out_writer(mm, ow, seq, freed, wr_vc, false);
                    pump_freed();
                }

                volatile TtMmTriscMailbox &m0 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(0u);
                volatile TtMmTriscMailbox &m1 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(1u);
                volatile TtMmTriscMailbox &m2 = *(volatile TtMmTriscMailbox *)TT_MM_TRISC_MAILBOX(2u);
                while (m0.done != s0 || m1.done != s1 || m2.done != s2) {
                    vis_pump_sender(mm, a_send, seq, total_steps, rd_issued);
                    vis_pump_sender(mm, w_send, seq, total_steps, rd_issued);
                    vis_pump_out_writer(mm, ow, seq, freed, wr_vc, true);
                    FENCE();
                }

                const MmStep step = mm_step_info(mm, t0);
                ow.active = true;
                ow.m0 = step.m0;
                ow.mc = step.mc;
                ow.n0 = step.n0;
                ow.nc = step.nc;
                ow.idx = 0u;
                ow.done_idx = 0u;
                ow.total = step.mc * step.nc;
                ow.base_t = t1;
                ow.pace_steps = (macro + 1u < macros && k_steps > 2u) ? (k_steps - 2u) : 0u;
                ow.next_macro_allow = (macro + 1u < macros) ? (macro + 2u) : 0u;
                if (macro + 1u == macros) {
                    while (ow.active) {
                        vis_pump_out_writer(mm, ow, seq, freed, wr_vc, true);
                    }
                }
            }
        }

        while ((a_send.active && a_send.next_t < total_steps) || (w_send.active && w_send.next_t < total_steps)) {
            vis_pump_sender(mm, a_send, seq, total_steps, rd_issued);
            vis_pump_sender(mm, w_send, seq, total_steps, rd_issued);
        }
        if (a_send.active) {
            while (!all_receivers_free(sync.a_free, mm.cols, seq, total_steps)) {
            }
        }
        if (w_send.active) {
            while (!all_receivers_free(sync.w_free, mm.rows, seq, total_steps)) {
            }
        }
    }
    sync_chip();
}

} // namespace nc_vis
