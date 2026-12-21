// SPDX-License-Identifier: Apache-2.0
// S6-GDP Super-Kernel Reader (NCRISC):
// Reads S, conv_w, conv_st, db_params, o_norm_w ONCE before t=0.
// Per step t: packs [q, k, v] -> cb_x (CB 3), computes exp_g -> cb_g (CB 4),
// beta[0..2] (row 0 only -> 32x fewer writes!) -> cb_beta (CB 5), gate -> cb_gate (CB 7).
#include <cmath>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kTileBytes = 4096;

inline uint32_t f32_to_bits(float f) {
    union { uint32_t u; float f; } x;
    x.f = f;
    return x.u;
}

__attribute__((noinline)) void zero_l1(uint32_t addr, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t chunk = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), addr + off, chunk);
    }
}

inline uint32_t fp32_row_off(uint32_t r) {
    return (r >= 16u) ? (2048u + (r - 16u) * 64u) : (r * 64u);
}

__attribute__((noinline)) void read_row_to_row(uint64_t src_noc, uint32_t src_r, uint32_t dst_l1, uint32_t dst_r) {
    const uint32_t s_off = fp32_row_off(src_r);
    const uint32_t d_off = fp32_row_off(dst_r);
    noc_async_read(src_noc + s_off, dst_l1 + d_off, 64);
    noc_async_read(src_noc + s_off + 1024u, dst_l1 + d_off + 1024u, 64);
}

__attribute__((noinline)) void fill_fp32_tile(uint32_t dst_tile_l1, uint32_t word) {
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(dst_tile_l1);
    for (uint32_t i = 0; i < 1024u; i += 4u) {
        p[i + 0u] = word; p[i + 1u] = word; p[i + 2u] = word; p[i + 3u] = word;
    }
}

__attribute__((noinline)) void fill_fp32_row0(uint32_t dst_tile_l1, uint32_t word) {
    volatile uint32_t* p0 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1);
    volatile uint32_t* p1 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + 1024u);
    for (uint32_t i = 0; i < 16u; ++i) {
        p0[i] = word;
        p1[i] = word;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t Nh = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr uint32_t qkvg_col_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t gate_col_tile0 = get_compile_time_arg_val(6);
    constexpr uint32_t db_col_tile0 = get_compile_time_arg_val(7);
    constexpr bool qkvg_is_dram = get_compile_time_arg_val(8) == 1;
    constexpr bool cw_is_dram = get_compile_time_arg_val(9) == 1;
    constexpr bool cst_is_dram = get_compile_time_arg_val(10) == 1;
    constexpr bool s_is_dram = get_compile_time_arg_val(11) == 1;
    constexpr bool dbp_is_dram = get_compile_time_arg_val(12) == 1;
    constexpr bool wnorm_is_dram = get_compile_time_arg_val(13) == 1;
    constexpr bool batch_mode = get_compile_time_arg_val(14) == 1;
    constexpr uint32_t kMaxSlots = get_compile_time_arg_val(15);
    constexpr bool slot_ids_is_dram = get_compile_time_arg_val(16) == 1;

    constexpr uint32_t S_tiles = Dk_tiles * Dv_tiles;  // 4 when Dv_tiles=1 (12-core split)
    constexpr uint32_t kFullDvTiles = 2u;

    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t dv_half = get_arg_val<uint32_t>(7);  // 0 or 1
    const auto qkvg_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<qkvg_is_dram>(), get_arg_val<uint32_t>(1), kTileBytes);
    const auto cw_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<cw_is_dram>(), get_arg_val<uint32_t>(2), kTileBytes);
    const auto cst_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<cst_is_dram>(), get_arg_val<uint32_t>(3), kTileBytes);
    const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s_is_dram>(), get_arg_val<uint32_t>(4), kTileBytes);
    const auto dbp_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<dbp_is_dram>(), get_arg_val<uint32_t>(5), kTileBytes);
    const auto wnorm_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<wnorm_is_dram>(), get_arg_val<uint32_t>(6), kTileBytes);

    // 1. Read S half (CB 0), conv_w (CB 1), conv_st (CB 2), db_params (CB 6), o_norm_w half (CB 8) ONCE!
    cb_reserve_back(0, S_tiles);
    cb_reserve_back(1, 4);
    cb_reserve_back(2, 3);
    cb_reserve_back(6, 1);
    cb_reserve_back(8, Dv_tiles);
    const uint32_t s_l1 = get_write_ptr(0);
    const uint32_t cw_l1 = get_write_ptr(1);
    const uint32_t cst_l1 = get_write_ptr(2);
    const uint32_t db_stg = get_write_ptr(6);
    const uint32_t wnorm_l1 = get_write_ptr(8);

    uint32_t slot = 0u;
    uint32_t batch_lane = 0u;
    if constexpr (batch_mode) {
        batch_lane = get_arg_val<uint32_t>(8) & 31u;
        const auto slot_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<slot_ids_is_dram>(), get_arg_val<uint32_t>(9), 128);
        noc_async_read(get_noc_addr(0, slot_acc), db_stg, 128);
        noc_async_read_barrier();
        const uint32_t raw_slot = reinterpret_cast<volatile uint32_t*>(db_stg)[batch_lane];
        slot = (raw_slot < kMaxSlots) ? raw_slot : 0u;
    }
    const uint32_t head_idx = slot * H + head;

    const uint32_t s_base_tile = head_idx * (Dk_tiles * kFullDvTiles);
    for (uint32_t dk = 0; dk < Dk_tiles; ++dk) {
        noc_async_read(get_noc_addr(s_base_tile + dk * kFullDvTiles + dv_half, s_acc), s_l1 + dk * kTileBytes, kTileBytes);
    }
    for (uint32_t i = 0; i < 4; ++i) {
        noc_async_read(get_noc_addr(head * 4u + i, cw_acc), cw_l1 + i * kTileBytes, kTileBytes);
    }
    for (uint32_t i = 0; i < 3; ++i) {
        noc_async_read(get_noc_addr(head_idx * 3u + i, cst_acc), cst_l1 + i * kTileBytes, kTileBytes);
    }
    noc_async_read(get_noc_addr(0, dbp_acc), db_stg, 128);
    noc_async_read(get_noc_addr(head * kFullDvTiles + dv_half, wnorm_acc), wnorm_l1, kTileBytes);
    // Zero row-0-only CBs ONCE before t=0 (cb_x=3, cb_beta=5, cb_gate=7)
    zero_l1(get_write_ptr(3), kTileBytes);
    zero_l1(get_write_ptr(5), Nh * kTileBytes);
    zero_l1(get_write_ptr(7), Dv_tiles * kTileBytes);
    noc_async_read_barrier();

    const float dt_bias = reinterpret_cast<volatile float*>(db_stg)[head];
    const float neg_exp_A = reinterpret_cast<volatile float*>(db_stg + 64u)[head];
    cb_push_back(0, S_tiles);
    cb_push_back(1, 4);
    cb_push_back(2, 3);
    cb_push_back(8, Dv_tiles);

    const uint32_t q_col0 = head * Dk_tiles;
    const uint32_t k_col0 = H * Dk_tiles + head * Nh * Dk_tiles;
    const uint32_t v_col0 = H * (1u + Nh) * Dk_tiles + head * Nh * kFullDvTiles;

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t row_idx = batch_mode ? batch_lane : t;
        const uint32_t tr = row_idx >> 5;
        const uint32_t r = row_idx & 31u;
        const uint32_t row_base = tr * qkvg_col_tiles;
        const uint32_t r_off = fp32_row_off(r);

        // A. Pack [q, k[0..2], v[0..2]] into cb_x (CB 3) AND read decay+beta into db_stg in one barrier!
        cb_reserve_back(3, 1);
        const uint32_t x_l1 = get_write_ptr(3);
        uint32_t dst_r = 0;
        for (uint32_t d = 0; d < Dk_tiles; ++d) {
            read_row_to_row(get_noc_addr(row_base + q_col0 + d, qkvg_acc), r, x_l1, dst_r++);
        }
        for (uint32_t d = 0; d < Nh * Dk_tiles; ++d) {
            read_row_to_row(get_noc_addr(row_base + k_col0 + d, qkvg_acc), r, x_l1, dst_r++);
        }
        for (uint32_t d = 0; d < Nh * kFullDvTiles; ++d) {
            read_row_to_row(get_noc_addr(row_base + v_col0 + d, qkvg_acc), r, x_l1, dst_r++);
        }
        const uint32_t db_t0 = row_base + db_col_tile0;
        noc_async_read(get_noc_addr(db_t0 + 0u, qkvg_acc) + r_off, db_stg, 64);
        noc_async_read(get_noc_addr(db_t0 + 1u, qkvg_acc) + r_off, db_stg + 64u, 64);
        noc_async_read(get_noc_addr(db_t0 + 1u, qkvg_acc) + r_off + 1024u, db_stg + 128u, 64);
        noc_async_read_barrier();
        cb_push_back(3, 1);

        // B. Compute exp_g -> cb_g (CB 4), beta[0..2] (row 0 only!) -> cb_beta (CB 5)
        auto* decay_row = reinterpret_cast<volatile float*>(db_stg);
        auto* beta_row = reinterpret_cast<volatile float*>(db_stg + 64u);
        const float dpb = decay_row[head] + dt_bias;
        const float sp = (dpb > 20.0f) ? dpb : logf(1.0f + expf(dpb));
        const float exp_g = expf(neg_exp_A * sp);
        cb_reserve_back(4, 1);
        fill_fp32_tile(get_write_ptr(4), f32_to_bits(exp_g));
        cb_push_back(4, 1);

        cb_reserve_back(5, Nh);
        const uint32_t b_l1 = get_write_ptr(5);
        for (uint32_t hh = 0; hh < Nh; ++hh) {
            const float rb = beta_row[head * Nh + hh];
            fill_fp32_row0(b_l1 + hh * kTileBytes, f32_to_bits(1.0f / (1.0f + expf(-rb))));
        }
        cb_push_back(5, Nh);

        // C. Read gate[t] half -> cb_gate (CB 7)
        cb_reserve_back(7, Dv_tiles);
        const uint32_t gate_l1 = get_write_ptr(7);
        const uint32_t g_base = row_base + gate_col_tile0 + head * kFullDvTiles + dv_half;
        read_row_to_row(get_noc_addr(g_base, qkvg_acc), r, gate_l1, 0);
        noc_async_read_barrier();
        cb_push_back(7, Dv_tiles);
    }
}
