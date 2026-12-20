// SPDX-License-Identifier: Apache-2.0
// Lever P2c: 1-Launch All-Core Fused Exact FP32 Block-Triangular Inversion T = (I + N)^-1.
//
// Input:  N     [H_local, nb, L, L] FP32 TILE_LAYOUT (strictly lower-triangular, L = Lt * 32)
// Output: T_out [H_local, nb, L, L] FP32 TILE_LAYOUT (unit lower-triangular, (I + N) @ T = I)
//
// Algorithm (100% hardware FPU/SFPU FP32 on TRISC — ZERO soft-float on NCRISC!):
//   - Partition H_local * nb independent LxL matrices across up to 110 cores.
//   - NCRISC builds 6 constant 32x32 binary masks (eye, m2, m4, m8, m16, m32) in L1 ONCE using
//     pure integer bitops, then streams diagonal tiles N[d,d] and off-diagonal tiles N[r,c] to TRISC.
//   - TRISC inverts each 32x32 diagonal block D_d = I + N[d,d] via exact 5-step recursive
//     block-triangular doubling (2->4->8->16->32: 8 single-tile HiFi4 matmuls, overflow-immune!),
//     then runs exact block forward-substitution for r = 0..Lt-1, c = 0..r-1:
//       * tmp     = sum_{k=c..r-1} N[r, k] @ T[k, c]
//       * T[r, c] = (-T_diag[r]) @ tmp
//     and packs each exact FP32 DST tile directly to both TRISC-private cb_T and output cb_Tout.
//   - BRISC writes lower-triangular tiles from cb_Tout and pre-zeroed tile for upper-triangular tiles.
//
// All dims (mat_begin, mat_end, Lt) and buffer addresses are runtime args -> 1 binary for B=32 & B=64.
// Plain noc_async_read / noc_async_write only (zero static VC, zero trid state latched, 0 B stack arrays).

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace {
constexpr uint32_t kTileBytes = 4096; // FP32 32x32 tile
constexpr uint32_t kFp32One   = 0x3F800000u;

// CB indices
constexpr uint32_t cb_Ndiag     = 0;  // Lt tiles (UnpackToDestFp32): N[d, d]
constexpr uint32_t cb_Noff      = 1;  // Lt*(Lt-1)/2 tiles (Default): N[r, c] for r > c
constexpr uint32_t cb_masks     = 2;  // 6 tiles (UnpackToDestFp32): eye, m2, m4, m8, m16, m32
constexpr uint32_t cb_Tdiag     = 3;  // Lt tiles (UnpackToDestFp32): TRISC-private T_diag[d]
constexpr uint32_t cb_negTdiag  = 4;  // Lt tiles (Default): TRISC-private -T_diag[d]
constexpr uint32_t cb_T         = 16; // n_tri tiles (Default): TRISC-private T[r, c] for matmul
constexpr uint32_t cb_tmp       = 17; // 1 tile (UnpackToDestFp32): scratch for SFPU sub
constexpr uint32_t cb_Td_sfpu   = 18; // 1 tile (UnpackToDestFp32): current diagonal T_d
constexpr uint32_t cb_Td_mm     = 19; // 1 tile (Default): T_d copy for matmul
constexpr uint32_t cb_B_mm      = 20; // 1 tile (Default): B = N_d * mask for matmul
constexpr uint32_t cb_TB_mm     = 21; // 1 tile (Default): TB = T_d @ B (and off-diag tmp) for matmul
constexpr uint32_t cb_Tout      = 24; // n_tri tiles (Default): output to BRISC (TRISC pushes, BRISC pops)
constexpr uint32_t cb_zero      = 25; // 1 tile (Default): zeroed on BRISC

inline uint32_t tri_idx(uint32_t r, uint32_t c) {
    return (r * (r + 1)) / 2 + c;
}
inline uint32_t off_idx(uint32_t r, uint32_t c) {
    return (r * (r - 1)) / 2 + c;
}
inline uint32_t tile_elem(uint32_t i, uint32_t j) {
    return (((i >> 4) << 1) | (j >> 4)) * 256u + ((i & 15u) << 4) + (j & 15u);
}
} // namespace

#if defined(COMPILE_FOR_NCRISC)
void kernel_main() {
    const uint32_t mat_begin = get_arg_val<uint32_t>(0);
    const uint32_t mat_end   = get_arg_val<uint32_t>(1);
    const uint32_t Lt        = get_arg_val<uint32_t>(2);
    const uint32_t addr_N    = get_arg_val<uint32_t>(3);

    constexpr auto a_N = TensorAccessorArgs<0>();
    const auto g_N = TensorAccessor(a_N, addr_N, kTileBytes);

    const uint32_t n_off = (Lt * (Lt - 1)) / 2;
    const uint32_t mat_tiles = Lt * Lt;

    // Build 6 constant 32x32 FP32 mask tiles ONCE using pure integer bitops (0 floats!)
    cb_reserve_back(cb_masks, 6);
    const uint32_t m_base = get_write_ptr(cb_masks);
    volatile uint32_t* p_eye = reinterpret_cast<volatile uint32_t*>(m_base + 0 * kTileBytes);
    volatile uint32_t* p_m2  = reinterpret_cast<volatile uint32_t*>(m_base + 1 * kTileBytes);
    volatile uint32_t* p_m4  = reinterpret_cast<volatile uint32_t*>(m_base + 2 * kTileBytes);
    volatile uint32_t* p_m8  = reinterpret_cast<volatile uint32_t*>(m_base + 3 * kTileBytes);
    volatile uint32_t* p_m16 = reinterpret_cast<volatile uint32_t*>(m_base + 4 * kTileBytes);
    volatile uint32_t* p_m32 = reinterpret_cast<volatile uint32_t*>(m_base + 5 * kTileBytes);

    for (uint32_t i = 0; i < 32; ++i) {
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t idx = tile_elem(i, j);
            p_eye[idx] = (i == j) ? kFp32One : 0u;
            p_m2[idx]  = (((i >> 1) == (j >> 1)) && (i > j)) ? kFp32One : 0u;
            p_m4[idx]  = (((i >> 2) == (j >> 2)) && (((i >> 1) & 1u) == 1u) && (((j >> 1) & 1u) == 0u)) ? kFp32One : 0u;
            p_m8[idx]  = (((i >> 3) == (j >> 3)) && (((i >> 2) & 1u) == 1u) && (((j >> 2) & 1u) == 0u)) ? kFp32One : 0u;
            p_m16[idx] = (((i >> 4) == (j >> 4)) && (((i >> 3) & 1u) == 1u) && (((j >> 3) & 1u) == 0u)) ? kFp32One : 0u;
            p_m32[idx] = ((((i >> 4) & 1u) == 1u) && (((j >> 4) & 1u) == 0u)) ? kFp32One : 0u;
        }
    }
    cb_push_back(cb_masks, 6);

    for (uint32_t m = mat_begin; m < mat_end; ++m) {
        const uint32_t base_tile = m * mat_tiles;

        cb_reserve_back(cb_Ndiag, Lt);
        cb_reserve_back(cb_Noff, n_off);
        const uint32_t nd_base = get_write_ptr(cb_Ndiag);
        const uint32_t no_base = get_write_ptr(cb_Noff);

        for (uint32_t d = 0; d < Lt; ++d) {
            noc_async_read(g_N.get_noc_addr(base_tile + d * Lt + d), nd_base + d * kTileBytes, kTileBytes);
        }
        for (uint32_t r = 1; r < Lt; ++r) {
            for (uint32_t c = 0; c < r; ++c) {
                uint32_t oi = off_idx(r, c);
                noc_async_read(g_N.get_noc_addr(base_tile + r * Lt + c), no_base + oi * kTileBytes, kTileBytes);
            }
        }
        noc_async_read_barrier();

        cb_push_back(cb_Ndiag, Lt);
        cb_push_back(cb_Noff, n_off);
    }
}

#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    const uint32_t mat_begin  = get_arg_val<uint32_t>(0);
    const uint32_t mat_end    = get_arg_val<uint32_t>(1);
    const uint32_t Lt         = get_arg_val<uint32_t>(2);
    const uint32_t addr_Tout  = get_arg_val<uint32_t>(3);

    constexpr auto a_Tout = TensorAccessorArgs<0>();
    const auto g_Tout = TensorAccessor(a_Tout, addr_Tout, kTileBytes);

    const uint32_t n_tri = (Lt * (Lt + 1)) / 2;
    const uint32_t mat_tiles = Lt * Lt;

    // Pre-zero 1 tile in cb_zero for strictly-upper-triangular output tiles
    const uint32_t z_l1 = get_write_ptr(cb_zero);
    volatile uint32_t* z32 = reinterpret_cast<volatile uint32_t*>(z_l1);
    for (uint32_t i = 0; i < 1024; ++i) z32[i] = 0u;

    for (uint32_t m = mat_begin; m < mat_end; ++m) {
        const uint32_t base_tile = m * mat_tiles;
        cb_wait_front(cb_Tout, n_tri);
        const uint32_t t_base = get_read_ptr(cb_Tout);

        for (uint32_t r = 0; r < Lt; ++r) {
            for (uint32_t c = 0; c <= r; ++c) {
                uint32_t ti = tri_idx(r, c);
                noc_async_write(t_base + ti * kTileBytes, g_Tout.get_noc_addr(base_tile + r * Lt + c), kTileBytes);
            }
            for (uint32_t c = r + 1; c < Lt; ++c) {
                noc_async_write(z_l1, g_Tout.get_noc_addr(base_tile + r * Lt + c), kTileBytes);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_Tout, n_tri);
    }
}

#else // TRISC
void kernel_main() {
    const uint32_t mat_begin = get_arg_val<uint32_t>(0);
    const uint32_t mat_end   = get_arg_val<uint32_t>(1);
    const uint32_t Lt        = get_arg_val<uint32_t>(2);

    const uint32_t n_off = (Lt * (Lt - 1)) / 2;
    const uint32_t n_tri = (Lt * (Lt + 1)) / 2;

    // Wait once for constant masks: [0]=eye, [1]=m2, [2]=m4, [3]=m8, [4]=m16, [5]=m32
    cb_wait_front(cb_masks, 6);

    for (uint32_t m = mat_begin; m < mat_end; ++m) {
        cb_wait_front(cb_Ndiag, Lt);
        cb_wait_front(cb_Noff, n_off);

        // Phase 1: Invert each 32x32 diagonal block D_d = I + N[d, d] on hardware FPU/SFPU!
        for (uint32_t d = 0; d < Lt; ++d) {
            // Base 2x2: T_d = eye - (N_d * m2) -> pack to cb_Td_sfpu and cb_Td_mm
            cb_reserve_back(cb_Td_sfpu, 1);
            cb_reserve_back(cb_Td_mm, 1);
            unary_op_init_common(cb_Ndiag, cb_Td_sfpu);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_Ndiag);
            copy_tile(cb_Ndiag, d, 0);
            copy_tile_to_dst_init_short(cb_masks);
            copy_tile(cb_masks, 1, 1); // m2
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 1);  // DST[1] = N_d * m2
            copy_tile_to_dst_init_short(cb_masks);
            copy_tile(cb_masks, 0, 0); // eye
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);  // DST[0] = eye - N_d * m2
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_Td_sfpu, 0);
            pack_tile(0, cb_Td_mm, 0);
            tile_regs_release();
            cb_push_back(cb_Td_sfpu, 1);
            cb_push_back(cb_Td_mm, 1);

            // 4 recursive doubling merges: s=2 (m4), 3 (m8), 4 (m16), 5 (m32)
            for (uint32_t s = 2; s <= 5; ++s) {
                cb_wait_front(cb_Td_sfpu, 1);
                cb_wait_front(cb_Td_mm, 1);

                // B = N_d * mask[s] -> cb_B_mm
                cb_reserve_back(cb_B_mm, 1);
                unary_op_init_common(cb_Ndiag, cb_B_mm);
                tile_regs_acquire();
                copy_tile_to_dst_init_short(cb_Ndiag);
                copy_tile(cb_Ndiag, d, 0);
                copy_tile_to_dst_init_short(cb_masks);
                copy_tile(cb_masks, s, 1);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_B_mm, 0);
                tile_regs_release();
                cb_push_back(cb_B_mm, 1);

                // TB = T_d @ B -> cb_TB_mm
                cb_wait_front(cb_B_mm, 1);
                cb_reserve_back(cb_TB_mm, 1);
                mm_init(cb_Td_mm, cb_B_mm, cb_TB_mm);
                tile_regs_acquire();
                matmul_tiles(cb_Td_mm, cb_B_mm, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_TB_mm, 0);
                tile_regs_release();
                cb_push_back(cb_TB_mm, 1);
                cb_pop_front(cb_B_mm, 1);

                // TBT = TB @ T_d -> cb_tmp (UnpackToDestFp32)
                cb_wait_front(cb_TB_mm, 1);
                cb_reserve_back(cb_tmp, 1);
                mm_init(cb_TB_mm, cb_Td_mm, cb_tmp);
                tile_regs_acquire();
                matmul_tiles(cb_TB_mm, cb_Td_mm, 0, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_tmp, 0);
                tile_regs_release();
                cb_push_back(cb_tmp, 1);
                cb_pop_front(cb_TB_mm, 1);

                // T_nxt = T_d - TBT -> DST[0]
                cb_wait_front(cb_tmp, 1);
                if (s < 5) {
                    // Intermediate merge: update cb_Td_sfpu and cb_Td_mm (2-tile CBs -> zero 1-tile pop/reserve race!)
                    cb_reserve_back(cb_Td_sfpu, 1);
                    cb_reserve_back(cb_Td_mm, 1);
                    unary_op_init_common(cb_Td_sfpu, cb_Td_sfpu);
                    tile_regs_acquire();
                    copy_tile_to_dst_init_short(cb_Td_sfpu);
                    copy_tile(cb_Td_sfpu, 0, 0);
                    copy_tile_to_dst_init_short(cb_tmp);
                    copy_tile(cb_tmp, 0, 1);
                    sub_binary_tile_init();
                    sub_binary_tile(0, 1, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_Td_sfpu, 0);
                    pack_tile(0, cb_Td_mm, 0);
                    tile_regs_release();
                    cb_push_back(cb_Td_sfpu, 1);
                    cb_push_back(cb_Td_mm, 1);
                    cb_pop_front(cb_Td_sfpu, 1);
                    cb_pop_front(cb_Td_mm, 1);
                    cb_pop_front(cb_tmp, 1);
                } else {
                    // Final merge (s == 5): pack T_diag[d] -> cb_Tdiag and -T_diag[d] -> cb_negTdiag
                    cb_reserve_back(cb_Tdiag, 1);
                    cb_reserve_back(cb_negTdiag, 1);
                    unary_op_init_common(cb_Td_sfpu, cb_Tdiag);
                    tile_regs_acquire();
                    copy_tile_to_dst_init_short(cb_Td_sfpu);
                    copy_tile(cb_Td_sfpu, 0, 0);
                    copy_tile_to_dst_init_short(cb_tmp);
                    copy_tile(cb_tmp, 0, 1);
                    sub_binary_tile_init();
                    sub_binary_tile(0, 1, 0);
                    // Also compute -T_diag[d] in DST[1]: copy DST[0] not needed; re-sub (1 - 0) or negative_tile!
                    copy_tile_to_dst_init_short(cb_Td_sfpu);
                    copy_tile(cb_Td_sfpu, 0, 1);
                    copy_tile_to_dst_init_short(cb_tmp);
                    copy_tile(cb_tmp, 0, 2);
                    sub_binary_tile_init();
                    sub_binary_tile(2, 1, 1); // DST[1] = TBT - T_d = -T_diag[d]!
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_Tdiag, 0);
                    pack_tile(1, cb_negTdiag, 0);
                    tile_regs_release();
                    cb_push_back(cb_Tdiag, 1);
                    cb_push_back(cb_negTdiag, 1);
                    cb_pop_front(cb_Td_sfpu, 1);
                    cb_pop_front(cb_Td_mm, 1);
                    cb_pop_front(cb_tmp, 1);
                }
            }
        }

        cb_wait_front(cb_Tdiag, Lt);
        cb_wait_front(cb_negTdiag, Lt);

        // Phase 2: Exact block forward-substitution for r = 0..Lt-1
        for (uint32_t r = 0; r < Lt; ++r) {
            for (uint32_t c = 0; c < r; ++c) {
                // 1. tmp = sum_{k=c..r-1} N[r, k] @ T[k, c] -> cb_TB_mm (Default)
                cb_reserve_back(cb_TB_mm, 1);
                mm_init(cb_Noff, cb_T, cb_TB_mm);
                tile_regs_acquire();
                for (uint32_t k = c; k < r; ++k) {
                    matmul_tiles(cb_Noff, cb_T, off_idx(r, k), tri_idx(k, c), 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_TB_mm, 0);
                tile_regs_release();
                cb_push_back(cb_TB_mm, 1);

                // 2. T[r, c] = (-T_diag[r]) @ tmp -> pack exact FP32 DST[0] to both cb_T and cb_Tout
                cb_wait_front(cb_TB_mm, 1);
                cb_reserve_back(cb_T, 1);
                cb_reserve_back(cb_Tout, 1);
                mm_init(cb_negTdiag, cb_TB_mm, cb_T);
                tile_regs_acquire();
                matmul_tiles(cb_negTdiag, cb_TB_mm, r, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_T, 0);
                pack_tile(0, cb_Tout, 0);
                tile_regs_release();
                cb_push_back(cb_T, 1);
                cb_push_back(cb_Tout, 1);
                cb_pop_front(cb_TB_mm, 1);
            }

            // 3. Copy diagonal T_diag[r] (UnpackToDestFp32) -> exact FP32 DST[0] -> both cb_T and cb_Tout
            cb_reserve_back(cb_T, 1);
            cb_reserve_back(cb_Tout, 1);
            unary_op_init_common(cb_Tdiag, cb_T);
            copy_tile_to_dst_init_short(cb_Tdiag);
            tile_regs_acquire();
            copy_tile(cb_Tdiag, r, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_T, 0);
            pack_tile(0, cb_Tout, 0);
            tile_regs_release();
            cb_push_back(cb_T, 1);
            cb_push_back(cb_Tout, 1);

            cb_wait_front(cb_T, tri_idx(r, r) + 1);
        }

        cb_pop_front(cb_T, n_tri);
        cb_pop_front(cb_Tdiag, Lt);
        cb_pop_front(cb_negTdiag, Lt);
        cb_pop_front(cb_Ndiag, Lt);
        cb_pop_front(cb_Noff, n_off);
    }

    cb_pop_front(cb_masks, 6);
}
#endif
