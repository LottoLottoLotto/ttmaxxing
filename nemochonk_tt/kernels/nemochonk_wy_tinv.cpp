// SPDX-License-Identifier: Apache-2.0
// Lever P2c: 1-Launch All-Core Fused Exact FP32 Block-Triangular Inversion T = (I + N)^-1.
//
// Input:  N     [H_local, nb, L, L] FP32 TILE_LAYOUT (strictly lower-triangular, L = Lt * 32)
// Output: T_out [H_local, nb, L, L] FP32 TILE_LAYOUT (unit lower-triangular, (I + N) @ T = I)
//
// Algorithm (100% IEEE FP32, zero BF16 truncation, zero overflow):
//   - Partition H_local * nb independent LxL matrices across up to 110 cores (1-2 matrices/core).
//   - NCRISC reads the Lt*(Lt+1)/2 lower-triangular tiles of N:
//       * Inverts each 32x32 diagonal block D_d = I + N[d, d] in exact FP32 -> T_diag[d] and -T_diag[d].
//       * Streams strictly-lower off-diagonal tiles N[r, c] (r > c) to TRISC.
//   - TRISC performs exact block forward-substitution for r = 1..Lt-1, c = 0..r-1:
//       * tmp     = sum_{k=c..r-1} N[r, k] @ T[k, c]   (FP32 DEST HiFi4 matmul_tiles)
//       * T[r, c] = (-T_diag[r]) @ tmp                  (FP32 DEST HiFi4 matmul_tiles)
//   - BRISC writes lower-triangular tiles from cb_Tout and pre-zeroed tile for upper-triangular tiles.
//
// All dims (mat_begin, mat_end, Lt) and buffer addresses are runtime args -> 1 binary for B=32 & B=64.
// Plain noc_async_read / noc_async_write only (zero static VC, zero trid state latched).

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/tile_move_copy.h"
#endif

namespace {
constexpr uint32_t kTileBytes = 4096; // FP32 32x32 tile

// CB indices
constexpr uint32_t cb_Tdiag      = 0;  // Lt tiles: T_diag[0..Lt-1]
constexpr uint32_t cb_negTdiag   = 1;  // Lt tiles: -T_diag[0..Lt-1]
constexpr uint32_t cb_Noff       = 2;  // Lt*(Lt-1)/2 tiles: N[r, c] for r > c (packed order)
constexpr uint32_t cb_nc_scratch = 3;  // 2 tiles (8 KB) NCRISC-private L1 scratchpad (n_blk + t_blk; NEVER on 8KB LDM stack!)
constexpr uint32_t cb_T          = 16; // Lt*(Lt+1)/2 tiles: TRISC-private working buffer (NEVER popped by BRISC!)
constexpr uint32_t cb_tmp        = 17; // 1 tile scratch
constexpr uint32_t cb_Tout       = 24; // Lt*(Lt+1)/2 tiles output to BRISC (TRISC pushes once, BRISC pops once)
constexpr uint32_t cb_zero       = 25; // 1 tile zeroed on BRISC

inline uint32_t tri_idx(uint32_t r, uint32_t c) {
    return (r * (r + 1)) / 2 + c;
}
inline uint32_t off_idx(uint32_t r, uint32_t c) {
    // Strictly lower triangular (r >= 1, 0 <= c < r)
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

    // Use L1 scratchpad CB (8 KB) for 32x32 diagonal inversion — NEVER allocate >256B on NCRISC's 8 KB LDM stack!
    const uint32_t sc_base = get_write_ptr(cb_nc_scratch);
    float* n_blk = reinterpret_cast<float*>(sc_base);
    float* t_blk = reinterpret_cast<float*>(sc_base + kTileBytes);

    for (uint32_t m = mat_begin; m < mat_end; ++m) {
        const uint32_t base_tile = m * mat_tiles;

        // 1. Read diagonal tiles N[d, d] into cb_Tdiag, invert (I + N[d, d]) in FP32
        cb_reserve_back(cb_Tdiag, Lt);
        cb_reserve_back(cb_negTdiag, Lt);
        const uint32_t td_base = get_write_ptr(cb_Tdiag);
        const uint32_t ntd_base = get_write_ptr(cb_negTdiag);

        for (uint32_t d = 0; d < Lt; ++d) {
            noc_async_read(g_N.get_noc_addr(base_tile + d * Lt + d), td_base + d * kTileBytes, kTileBytes);
        }
        // Also read all strictly-lower off-diagonal tiles in parallel!
        cb_reserve_back(cb_Noff, n_off);
        const uint32_t noff_base = get_write_ptr(cb_Noff);
        for (uint32_t r = 1; r < Lt; ++r) {
            for (uint32_t c = 0; c < r; ++c) {
                uint32_t oi = off_idx(r, c);
                noc_async_read(g_N.get_noc_addr(base_tile + r * Lt + c), noff_base + oi * kTileBytes, kTileBytes);
            }
        }
        noc_async_read_barrier();

        // Exact 32x32 unit lower-triangular inversion for each diagonal tile
        for (uint32_t d = 0; d < Lt; ++d) {
            float* td = reinterpret_cast<float*>(td_base + d * kTileBytes);
            float* ntd = reinterpret_cast<float*>(ntd_base + d * kTileBytes);
            for (uint32_t i = 0; i < 32; ++i) {
                for (uint32_t j = 0; j < i; ++j) {
                    n_blk[i * 32 + j] = td[tile_elem(i, j)];
                }
                t_blk[i * 32 + i] = 1.0f;
                for (uint32_t j = i + 1; j < 32; ++j) {
                    t_blk[i * 32 + j] = 0.0f;
                }
            }
            for (uint32_t i = 1; i < 32; ++i) {
                for (uint32_t j = 0; j < i; ++j) {
                    float acc = -n_blk[i * 32 + j];
                    for (uint32_t k = j + 1; k < i; ++k) {
                        acc -= n_blk[i * 32 + k] * t_blk[k * 32 + j];
                    }
                    t_blk[i * 32 + j] = acc;
                }
            }
            for (uint32_t i = 0; i < 32; ++i) {
                for (uint32_t j = 0; j < 32; ++j) {
                    float v = t_blk[i * 32 + j];
                    uint32_t idx = tile_elem(i, j);
                    td[idx] = v;
                    ntd[idx] = -v;
                }
            }
        }

        cb_push_back(cb_Tdiag, Lt);
        cb_push_back(cb_negTdiag, Lt);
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

    for (uint32_t m = mat_begin; m < mat_end; ++m) {
        cb_wait_front(cb_Tdiag, Lt);
        cb_wait_front(cb_negTdiag, Lt);
        cb_wait_front(cb_Noff, n_off);

        // Compute cb_T (TRISC-private CB, NEVER touched by BRISC!) row by row:
        for (uint32_t r = 0; r < Lt; ++r) {
            cb_reserve_back(cb_T, r + 1);

            for (uint32_t c = 0; c < r; ++c) {
                // 1. tmp = sum_{k=c..r-1} N[r, k] @ T[k, c]
                cb_reserve_back(cb_tmp, 1);
                mm_init(cb_Noff, cb_T, cb_tmp);
                tile_regs_acquire();
                for (uint32_t k = c; k < r; ++k) {
                    matmul_tiles(cb_Noff, cb_T, off_idx(r, k), tri_idx(k, c), 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_tmp, 0);
                tile_regs_release();
                cb_push_back(cb_tmp, 1);

                // 2. T[r, c] = (-T_diag[r]) @ tmp -> cb_T[c] within this row's reservation
                cb_wait_front(cb_tmp, 1);
                mm_init(cb_negTdiag, cb_tmp, cb_T);
                tile_regs_acquire();
                matmul_tiles(cb_negTdiag, cb_tmp, r, 0, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_T, c);
                tile_regs_release();
                cb_pop_front(cb_tmp, 1);
            }

            // 3. Copy diagonal T_diag[r] -> cb_T[r] within this row's reservation
            unary_op_init_common(cb_Tdiag, cb_T);
            copy_tile_to_dst_init_short(cb_Tdiag);
            tile_regs_acquire();
            copy_tile(cb_Tdiag, r, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_T, r);
            tile_regs_release();

            cb_push_back(cb_T, r + 1);
            cb_wait_front(cb_T, tri_idx(r, r) + 1);
        }

        // Copy completed cb_T -> cb_Tout once and push to BRISC (no shared-CB wait/pop race!)
        cb_reserve_back(cb_Tout, n_tri);
        unary_op_init_common(cb_T, cb_Tout);
        copy_tile_to_dst_init_short(cb_T);
        for (uint32_t i = 0; i < n_tri; ++i) {
            tile_regs_acquire();
            copy_tile(cb_T, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_Tout, i);
            tile_regs_release();
        }
        cb_push_back(cb_Tout, n_tri);
        cb_pop_front(cb_T, n_tri);

        cb_pop_front(cb_Tdiag, Lt);
        cb_pop_front(cb_negTdiag, Lt);
        cb_pop_front(cb_Noff, n_off);
    }
}
#endif
