// SPDX-License-Identifier: Apache-2.0
// S6-GDP Super-Kernel Writer (BRISC):
// Stage A: computes 4 scalar L2 inv_norms -> cb_inv, writes conv snap/final,
//          unpacks cb_y directly into local L1 cb_q (CB 9), cb_k (CB 10), cb_v (CB 11) (ZERO NOC!).
// Stage B: computes 1 scalar RMS inv_norm -> cb_inv, writes BF16 d3_norm, writes S snap/final.
#include <cmath>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kBf16TileBytes = 2048;
constexpr uint32_t kOneBits = 0x3F800000u;

inline float bits_to_f32(uint32_t b) {
    union { uint32_t u; float f; } x;
    x.u = b;
    return x.f;
}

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

inline uint32_t bf16_row_off(uint32_t r) {
    return (r >= 16u) ? (1024u + (r - 16u) * 32u) : (r * 32u);
}

__attribute__((noinline)) void copy_fp32_row_to_row0_l1(uint32_t src_tile_l1, uint32_t src_r, uint32_t dst_tile_l1) {
    const uint32_t s_off = fp32_row_off(src_r);
    auto* s0 = reinterpret_cast<volatile uint32_t*>(src_tile_l1 + s_off);
    auto* s1 = reinterpret_cast<volatile uint32_t*>(src_tile_l1 + s_off + 1024u);
    auto* d0 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1);
    auto* d1 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + 1024u);
    for (uint32_t i = 0; i < 16u; ++i) {
        d0[i] = s0[i];
        d1[i] = s1[i];
    }
}

__attribute__((noinline)) void copy_bf16_row0_to_row_l1(uint32_t src_tile_l1, uint32_t dst_tile_l1, uint32_t r) {
    const uint32_t d_off = bf16_row_off(r);
    auto* s0 = reinterpret_cast<volatile uint32_t*>(src_tile_l1);
    auto* s1 = reinterpret_cast<volatile uint32_t*>(src_tile_l1 + 512u);
    auto* d0 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + d_off);
    auto* d1 = reinterpret_cast<volatile uint32_t*>(dst_tile_l1 + d_off + 512u);
    for (uint32_t i = 0; i < 8u; ++i) {
        d0[i] = s0[i];
        d1[i] = s1[i];
    }
}

__attribute__((noinline)) void fill_row_bits(uint32_t tile_l1, uint32_t r, uint32_t bits) {
    const uint32_t off = fp32_row_off(r);
    auto* p0 = reinterpret_cast<volatile uint32_t*>(tile_l1 + off);
    auto* p1 = reinterpret_cast<volatile uint32_t*>(tile_l1 + off + 1024u);
    for (uint32_t i = 0; i < 16u; ++i) {
        p0[i] = bits;
        p1[i] = bits;
    }
}

__attribute__((noinline)) uint32_t compute_inv_norm_bits(uint32_t ysq_l1, uint32_t r0, uint32_t Dk_tiles, float eps, float scale) {
    float sum_sq = 0.0f;
    for (uint32_t d = 0; d < Dk_tiles; ++d) {
        const uint32_t off = fp32_row_off(r0 + d);
        auto* s0 = reinterpret_cast<volatile float*>(ysq_l1 + off);
        auto* s1 = reinterpret_cast<volatile float*>(ysq_l1 + off + 1024u);
        for (uint32_t i = 0; i < 16u; ++i) {
            sum_sq += s0[i] + s1[i];
        }
    }
    float norm = sqrtf(sum_sq);
    if (norm < eps) norm = eps;
    return f32_to_bits(scale / norm);
}
template <typename Acc>
__attribute__((noinline)) void write_cb_f32_strided(uint32_t cb, uint32_t count, uint32_t dst_base, uint32_t stride, const Acc& acc) {
    cb_wait_front(cb, count);
    const uint32_t src = get_read_ptr(cb);
    for (uint32_t i = 0; i < count; ++i) {
        noc_async_write(src + i * kFp32TileBytes, get_noc_addr(dst_base + i * stride, acc), kFp32TileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb, count);
}
__attribute__((noinline)) void peer_send16(uint32_t src_addr, uint32_t px, uint32_t py, uint32_t sem_addr) {
    noc_async_write(src_addr, get_noc_addr(px, py, src_addr), 16);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(px, py, sem_addr), 1);
    noc_async_atomic_barrier();
}

__attribute__((noinline)) void peer_wait(volatile tt_l1_ptr uint32_t* sem_ptr) {
    noc_semaphore_wait(sem_ptr, 1);
    noc_semaphore_set(sem_ptr, 0);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t Dk_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t Dv_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t Nh = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr bool save_snaps = get_compile_time_arg_val(4) == 1;
    constexpr bool out_is_dram = get_compile_time_arg_val(5) == 1;
    constexpr bool s_is_dram = get_compile_time_arg_val(6) == 1;
    constexpr bool s_snap_is_dram = get_compile_time_arg_val(7) == 1;
    constexpr bool cst_is_dram = get_compile_time_arg_val(8) == 1;
    constexpr bool c_snap_is_dram = get_compile_time_arg_val(9) == 1;
    constexpr bool batch_mode = get_compile_time_arg_val(10) == 1;
    constexpr uint32_t kMaxSlots = get_compile_time_arg_val(11);
    constexpr bool slot_ids_is_dram = get_compile_time_arg_val(12) == 1;

    constexpr uint32_t S_tiles = Dk_tiles * Dv_tiles;  // 4 when Dv_tiles=1
    constexpr uint32_t kFullDvTiles = 2u;

    const uint32_t head = get_arg_val<uint32_t>(0);
    const uint32_t num_heads = get_arg_val<uint32_t>(1);
    const auto out_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<out_is_dram>(), get_arg_val<uint32_t>(2), kBf16TileBytes);
    const auto s_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s_is_dram>(), get_arg_val<uint32_t>(3), kFp32TileBytes);
    const auto s_snap_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<s_snap_is_dram>(), get_arg_val<uint32_t>(4), kFp32TileBytes);
    const auto cst_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<cst_is_dram>(), get_arg_val<uint32_t>(5), kFp32TileBytes);
    const auto c_snap_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<c_snap_is_dram>(), get_arg_val<uint32_t>(6), kFp32TileBytes);
    const float q_scale = bits_to_f32(get_arg_val<uint32_t>(7));
    const float l2_eps = bits_to_f32(get_arg_val<uint32_t>(8));
    const float inv_dv = bits_to_f32(get_arg_val<uint32_t>(9));
    const float norm_eps = bits_to_f32(get_arg_val<uint32_t>(10));
    const uint32_t dv_half = get_arg_val<uint32_t>(11);
    const uint32_t peer_x = get_arg_val<uint32_t>(12);
    const uint32_t peer_y = get_arg_val<uint32_t>(13);

    const uint32_t out_col_tiles = num_heads * kFullDvTiles;
    const uint32_t sem0_addr = get_semaphore(0);
    const uint32_t sem1_addr = get_semaphore(1);
    auto* sem0_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
    auto* sem1_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);

    // Zero ostage (CB 26) AND local in-core cb_q (9), cb_k (10), cb_v (11) ONCE before t=0!
    cb_reserve_back(26, Dv_tiles);
    const uint32_t ostage_l1 = get_write_ptr(26);

    uint32_t slot = 0u;
    bool active = true;
    uint32_t batch_lane = 0u;
    if constexpr (batch_mode) {
        batch_lane = get_arg_val<uint32_t>(14) & 31u;
        const auto slot_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<slot_ids_is_dram>(), get_arg_val<uint32_t>(15), 128);
        noc_async_read(get_noc_addr(0, slot_acc), ostage_l1, 128);
        noc_async_read_barrier();
        const uint32_t raw_slot = reinterpret_cast<volatile uint32_t*>(ostage_l1)[batch_lane];
        active = (raw_slot < kMaxSlots);
        slot = active ? raw_slot : 0u;
    }
    const uint32_t head_idx = slot * num_heads + head;
    const uint32_t s_base_tile = head_idx * (Dk_tiles * kFullDvTiles) + dv_half;

    zero_l1(ostage_l1, Dv_tiles * kBf16TileBytes);
    zero_l1(get_write_ptr(9), Dk_tiles * kFp32TileBytes);
    zero_l1(get_write_ptr(10), Nh * Dk_tiles * kFp32TileBytes);
    zero_l1(get_write_ptr(11), Nh * Dv_tiles * kFp32TileBytes);
    noc_async_read_barrier();

    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t tr = t >> 5;
        const uint32_t r = t & 31u;

        // ============================================================
        // STAGE A: Parallel 2-core L2 inv_norm (2x faster!) + conv state + in-core cb_y -> cb_q/k/v
        // ============================================================
        cb_wait_front(30, 1);
        cb_reserve_back(31, 1);
        const uint32_t ysq_l1 = get_read_ptr(30);
        const uint32_t inv_l1 = get_write_ptr(31);
        const uint32_t mbox = ostage_l1 + 1920u;
        uint32_t inv4[4];
        if (dv_half == 0u) {
            inv4[0] = compute_inv_norm_bits(ysq_l1, 0u, Dk_tiles, l2_eps, q_scale);
            inv4[1] = compute_inv_norm_bits(ysq_l1, Dk_tiles, Dk_tiles, l2_eps, 1.0f);
            auto* mb_tx = reinterpret_cast<volatile uint32_t*>(mbox + 64u);
            mb_tx[0] = inv4[0]; mb_tx[1] = inv4[1];
            peer_send16(mbox + 64u, peer_x, peer_y, sem1_addr);
            peer_wait(sem0_ptr);
            auto* mb_rx = reinterpret_cast<volatile uint32_t*>(mbox);
            inv4[2] = mb_rx[0]; inv4[3] = mb_rx[1];
        } else {
            inv4[2] = compute_inv_norm_bits(ysq_l1, 2u * Dk_tiles, Dk_tiles, l2_eps, 1.0f);
            inv4[3] = compute_inv_norm_bits(ysq_l1, 3u * Dk_tiles, Dk_tiles, l2_eps, 1.0f);
            auto* mb_tx = reinterpret_cast<volatile uint32_t*>(mbox);
            mb_tx[0] = inv4[2]; mb_tx[1] = inv4[3];
            peer_send16(mbox, peer_x, peer_y, sem0_addr);
            peer_wait(sem1_ptr);
            auto* mb_rx = reinterpret_cast<volatile uint32_t*>(mbox + 64u);
            inv4[0] = mb_rx[0]; inv4[1] = mb_rx[1];
        }
        uint32_t rr = 0;
        for (uint32_t v = 0; v < 4u; ++v) {
            for (uint32_t d = 0; d < Dk_tiles; ++d) fill_row_bits(inv_l1, rr++, inv4[v]);
        }
        for (uint32_t hh = 0; hh < Nh; ++hh) {
            for (uint32_t d = 0; d < kFullDvTiles; ++d) fill_row_bits(inv_l1, rr++, kOneBits);
        }
        cb_pop_front(30, 1);
        cb_push_back(31, 1);

        // Conv state snapshot / final write (only dv_half == 0 writes to DRAM!)
        if (save_snaps && t + 1 < T) {
            if (dv_half == 0u) {
                write_cb_f32_strided(28, 3, (t * num_heads + head) * 3u, 1u, c_snap_acc);
            } else {
                cb_wait_front(28, 3); cb_pop_front(28, 3);
            }
        } else if (t + 1 == T) {
            if (dv_half == 0u && active) {
                write_cb_f32_strided(28, 3, head_idx * 3u, 1u, cst_acc);
            } else {
                cb_wait_front(28, 3); cb_pop_front(28, 3);
            }
        }

        // Unpack cb_y (27) directly into local L1 cb_q (9), cb_k (10), cb_v (11) (ZERO NOC!)
        cb_wait_front(27, 1);
        cb_reserve_back(9, Dk_tiles);
        cb_reserve_back(10, Nh * Dk_tiles);
        cb_reserve_back(11, Nh * Dv_tiles);
        const uint32_t y_l1 = get_read_ptr(27);
        const uint32_t q_l1 = get_write_ptr(9);
        const uint32_t k_l1 = get_write_ptr(10);
        const uint32_t v_l1 = get_write_ptr(11);
        uint32_t src_r = 0;
        for (uint32_t d = 0; d < Dk_tiles; ++d) {
            copy_fp32_row_to_row0_l1(y_l1, src_r++, q_l1 + d * kFp32TileBytes);
        }
        for (uint32_t d = 0; d < Nh * Dk_tiles; ++d) {
            copy_fp32_row_to_row0_l1(y_l1, src_r++, k_l1 + d * kFp32TileBytes);
        }
        for (uint32_t hh = 0; hh < Nh; ++hh) {
            copy_fp32_row_to_row0_l1(y_l1, src_r + hh * kFullDvTiles + dv_half, v_l1 + hh * kFp32TileBytes);
        }
        cb_pop_front(27, 1);
        cb_push_back(9, Dk_tiles);
        cb_push_back(10, Nh * Dk_tiles);
        cb_push_back(11, Nh * Dv_tiles);

        // ============================================================
        // STAGE B: 2-core RMS inv_norm sync (16 B!) + BF16 out + S write
        // ============================================================
        cb_wait_front(30, 1);
        cb_reserve_back(31, 1);
        const uint32_t sq_l1 = get_read_ptr(30);
        const uint32_t rinv_l1 = get_write_ptr(31);
        auto* f0 = reinterpret_cast<volatile float*>(sq_l1);
        auto* f1 = reinterpret_cast<volatile float*>(sq_l1 + 1024u);
        float sum_sq = 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) {
            sum_sq += f0[i] + f1[i];
        }
        cb_pop_front(30, 1);

        // 16-byte peer mailbox at end of ostage_l1 (offset 1920, unused for M<=4!)
        uint32_t inv_bits;
        if (dv_half == 1u) {
            reinterpret_cast<volatile float*>(mbox)[0] = sum_sq;
            peer_send16(mbox, peer_x, peer_y, sem0_addr);
            peer_wait(sem1_ptr);
            inv_bits = reinterpret_cast<volatile uint32_t*>(mbox + 64u)[0];
        } else {
            peer_wait(sem0_ptr);
            const float peer_sq = reinterpret_cast<volatile float*>(mbox)[0];
            inv_bits = f32_to_bits(1.0f / sqrtf((sum_sq + peer_sq) * inv_dv + norm_eps));
            reinterpret_cast<volatile uint32_t*>(mbox + 64u)[0] = inv_bits;
            peer_send16(mbox + 64u, peer_x, peer_y, sem1_addr);
        }
        auto* p0 = reinterpret_cast<volatile uint32_t*>(rinv_l1);
        auto* p1 = reinterpret_cast<volatile uint32_t*>(rinv_l1 + 1024u);
        for (uint32_t i = 0; i < 16u; ++i) {
            p0[i] = inv_bits;
            p1[i] = inv_bits;
        }
        cb_push_back(31, 1);

        cb_wait_front(24, Dv_tiles);
        const uint32_t o_src = get_read_ptr(24);
        if constexpr (batch_mode) {
            const uint32_t dst_tile = head * kFullDvTiles + dv_half;
            const uint64_t dst_noc = get_noc_addr(dst_tile, out_acc);
            const uint32_t r_off = bf16_row_off(batch_lane);
            noc_async_write(o_src, dst_noc + r_off, 32);
            noc_async_write(o_src + 512u, dst_noc + r_off + 512u, 32);
            noc_async_write_barrier();
            cb_pop_front(24, Dv_tiles);
        } else {
            copy_bf16_row0_to_row_l1(o_src, ostage_l1, r);
            cb_pop_front(24, Dv_tiles);

            if (r == 31u || t + 1 == T) {
                const uint32_t dst_tile = tr * out_col_tiles + head * kFullDvTiles + dv_half;
                noc_async_write(ostage_l1, get_noc_addr(dst_tile, out_acc), kBf16TileBytes);
                noc_async_write_barrier();
                if (t + 1 < T) {
                    zero_l1(ostage_l1, kBf16TileBytes);
                    noc_async_read_barrier();
                }
            }
        }

        if (save_snaps && t + 1 < T) {
            write_cb_f32_strided(25, S_tiles, (t * num_heads + head) * (Dk_tiles * kFullDvTiles) + dv_half, kFullDvTiles, s_snap_acc);
        } else if (t + 1 == T) {
            if (active) {
                write_cb_f32_strided(25, S_tiles, s_base_tile, kFullDvTiles, s_acc);
            } else {
                cb_wait_front(25, S_tiles); cb_pop_front(25, S_tiles);
            }
        }
    }

    cb_push_back(26, Dv_tiles);
}
