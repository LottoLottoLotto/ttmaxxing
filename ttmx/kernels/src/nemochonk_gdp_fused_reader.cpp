// SPDX-License-Identifier: Apache-2.0
// D3-GDP: Fused FP32 GDP Recurrence Reader (NCRISC):
// Reads S, db_params, o_norm_w ONCE before t=0; per step streams (q, k, v, gate, exp_g, beta).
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

inline void zero_l1(uint32_t addr, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t chunk = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), addr + off, chunk);
    }
}

inline void read_fp32_row_to_row0(uint64_t src_tile_noc, uint32_t r, uint32_t dst_tile_l1) {
    const uint32_t src_off = (r >= 16) ? (2048u + (r - 16u) * 64u) : (r * 64u);
    noc_async_read(src_tile_noc + src_off, dst_tile_l1, 64);
    noc_async_read(src_tile_noc + src_off + 1024u, dst_tile_l1 + 1024u, 64);
}

__attribute__((noinline)) void fill_fp32_tile(uint32_t dst_tile_l1, uint32_t word) {
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(dst_tile_l1);
    for (uint32_t i = 0; i < 1024u; i += 4u) {
        p[i + 0u] = word; p[i + 1u] = word; p[i + 2u] = word; p[i + 3u] = word;
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Nh = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr uint32_t qkvg_col_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t gate_col_tile0 = get_compile_time_arg_val(5);
    constexpr uint32_t db_col_tile0 = get_compile_time_arg_val(6);
    constexpr bool q_is_dram = get_compile_time_arg_val(7) == 1;
    constexpr bool k_is_dram = get_compile_time_arg_val(8) == 1;
    constexpr bool v_is_dram = get_compile_time_arg_val(9) == 1;
    constexpr bool db_is_dram = get_compile_time_arg_val(10) == 1;
    constexpr bool s_is_dram = get_compile_time_arg_val(11) == 1;
    constexpr bool dbp_is_dram = get_compile_time_arg_val(12) == 1;
    constexpr bool qkvg_is_dram = get_compile_time_arg_val(13) == 1;
    constexpr bool wnorm_is_dram = get_compile_time_arg_val(14) == 1;

    constexpr uint32_t S_tiles = Dk_tiles * Dv_tiles;
    constexpr uint32_t T_tiles = (T + 31u) / 32u;
    constexpr uint32_t T3_tiles = (T * Nh + 31u) / 32u;

    const uint32_t head = get_arg_val<uint32_t>(0);
    const auto q_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<q_is_dram>(), get_arg_val<uint32_t>(1), kTileBytes);
    const auto k_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<k_is_dram>(), get_arg_val<uint32_t>(2), kTileBytes);
    const auto v_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<v_is_dram>(), get_arg_val<uint32_t>(3), kTileBytes);
    const auto db_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<db_is_dram>(), get_arg_val<uint32_t>(4), kTileBytes);
    const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s_is_dram>(), get_arg_val<uint32_t>(5), kTileBytes);
    const auto dbp_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<dbp_is_dram>(), get_arg_val<uint32_t>(6), kTileBytes);
    const auto qkvg_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<qkvg_is_dram>(), get_arg_val<uint32_t>(7), kTileBytes);
    const auto wnorm_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<wnorm_is_dram>(), get_arg_val<uint32_t>(8), kTileBytes);

    // 1. Read S (CB 0), db_params (CB 6), and o_norm_w (CB 8) ONCE before t=0
    cb_reserve_back(0, S_tiles);
    cb_reserve_back(6, 1);
    cb_reserve_back(8, Dv_tiles);
    const uint32_t s_l1 = get_write_ptr(0);
    const uint32_t db_stg = get_write_ptr(6);
    const uint32_t wnorm_l1 = get_write_ptr(8);
    const uint32_t s_base_tile = head * S_tiles;
    for (uint32_t i = 0; i < S_tiles; ++i) {
        noc_async_read(get_noc_addr(s_base_tile + i, s_acc), s_l1 + i * kTileBytes, kTileBytes);
    }
    noc_async_read(get_noc_addr(0, dbp_acc), db_stg, 128);
    for (uint32_t d = 0; d < Dv_tiles; ++d) {
        noc_async_read(get_noc_addr(head * Dv_tiles + d, wnorm_acc), wnorm_l1 + d * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();
    const float dt_bias = reinterpret_cast<volatile float*>(db_stg)[head];
    const float neg_exp_A = reinterpret_cast<volatile float*>(db_stg + 64u)[head];
    cb_push_back(0, S_tiles);
    cb_push_back(8, Dv_tiles);

    const uint32_t q_head_base = head * T_tiles * Dk_tiles;
    const uint32_t k_head_base = head * T3_tiles * Dk_tiles;
    const uint32_t v_head_base = head * T3_tiles * Dv_tiles;

    // Zero row-0-only CBs ONCE before t=0 (rows 1..31 stay 0 forever; each step only overwrites row 0!)
    zero_l1(get_write_ptr(1), 2u * Dk_tiles * kTileBytes);
    zero_l1(get_write_ptr(2), Nh * Dk_tiles * kTileBytes);
    zero_l1(get_write_ptr(3), Nh * Dv_tiles * kTileBytes);
    zero_l1(get_write_ptr(7), 2u * Dv_tiles * kTileBytes);
    noc_async_read_barrier();

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t qt_tr = t >> 5;
        const uint32_t qt_r = t & 31u;
        const uint32_t r_off = (qt_r >= 16u) ? (2048u + (qt_r - 16u) * 64u) : (qt_r * 64u);

        const uint32_t db_t0 = (db_col_tile0 > 0u) ? (qt_tr * qkvg_col_tiles + db_col_tile0) : (qt_tr * 2u);
        noc_async_read(get_noc_addr(db_t0 + 0u, db_acc) + r_off, db_stg, 64);
        noc_async_read(get_noc_addr(db_t0 + 1u, db_acc) + r_off, db_stg + 64u, 64);
        noc_async_read(get_noc_addr(db_t0 + 1u, db_acc) + r_off + 1024u, db_stg + 128u, 64);
        noc_async_read_barrier();

        auto* decay_row = reinterpret_cast<volatile float*>(db_stg);
        auto* beta_row = reinterpret_cast<volatile float*>(db_stg + 64u);

        const float dpb = decay_row[head] + dt_bias;
        const float sp = (dpb > 20.0f) ? dpb : logf(1.0f + expf(dpb));
        const float exp_g = expf(neg_exp_A * sp);
        cb_reserve_back(4, 1);
        fill_fp32_tile(get_write_ptr(4), f32_to_bits(exp_g));
        cb_push_back(4, 1);

        cb_reserve_back(2, Nh * Dk_tiles);
        cb_reserve_back(3, Nh * Dv_tiles);
        cb_reserve_back(5, Nh);
        const uint32_t k_l1 = get_write_ptr(2);
        const uint32_t v_l1 = get_write_ptr(3);
        const uint32_t b_l1 = get_write_ptr(5);

        for (uint32_t hh = 0; hh < Nh; ++hh) {
            const uint32_t row3 = t * Nh + hh;
            const uint32_t tr3 = row3 >> 5;
            const uint32_t r3 = row3 & 31u;
            for (uint32_t d = 0; d < Dk_tiles; ++d) {
                read_fp32_row_to_row0(
                    get_noc_addr(k_head_base + tr3 * Dk_tiles + d, k_acc),
                    r3, k_l1 + (hh * Dk_tiles + d) * kTileBytes);
            }
            for (uint32_t d = 0; d < Dv_tiles; ++d) {
                read_fp32_row_to_row0(
                    get_noc_addr(v_head_base + tr3 * Dv_tiles + d, v_acc),
                    r3, v_l1 + (hh * Dv_tiles + d) * kTileBytes);
            }
            const float rb = beta_row[head * Nh + hh];
            fill_fp32_tile(b_l1 + hh * kTileBytes, f32_to_bits(1.0f / (1.0f + expf(-rb))));
        }
        noc_async_read_barrier();
        cb_push_back(2, Nh * Dk_tiles);
        cb_push_back(3, Nh * Dv_tiles);
        cb_push_back(5, Nh);

        // q[t] -> CB 1, and gate[t] -> CB 7
        cb_reserve_back(1, Dk_tiles);
        cb_reserve_back(7, Dv_tiles);
        const uint32_t q_l1 = get_write_ptr(1);
        const uint32_t gate_l1 = get_write_ptr(7);
        for (uint32_t d = 0; d < Dk_tiles; ++d) {
            read_fp32_row_to_row0(
                get_noc_addr(q_head_base + qt_tr * Dk_tiles + d, q_acc),
                qt_r, q_l1 + d * kTileBytes);
        }
        const uint32_t g_tile_base = qt_tr * qkvg_col_tiles + gate_col_tile0 + head * Dv_tiles;
        for (uint32_t d = 0; d < Dv_tiles; ++d) {
            read_fp32_row_to_row0(
                get_noc_addr(g_tile_base + d, qkvg_acc),
                qt_r, gate_l1 + d * kTileBytes);
        }
        noc_async_read_barrier();
        cb_push_back(1, Dk_tiles);
        cb_push_back(7, Dv_tiles);
    }
    cb_push_back(6, 1);
}
