// SPDX-License-Identifier: Apache-2.0
// Lever P2b: 1-Launch 12-Core Fused FP32 WY State Scan for NemoChonk GDP Prefill.
//
// Replaces the sequential nb-block Python loop (448-896 stock launches/layer = 11.5-20.6 ms)
// with ONE kernel launch across 12 cores (6 local heads x 2 Dv tile-columns).
// State S [4, 1] tiles (16 KB FP32/core) stays 100% resident in L1 across all nb blocks!
//
// Exact math per block b in 0..nb-1 (matching gdp_wy_prefill.py:180-209):
//   v_new[lt] = U[lt] - sum_{k=0..3} W[lt, k] @ S[k]          (FP32 SFPU sub)
//   o_b[bt]   = sum_{k=0..3} qd[bt, k] @ S[k]
//             + sum_{lt=0..Lt-1} intra[bt, lt] @ v_new[lt]    (FP32 DEST matmul accumulation)
//   S[k]      = S[k] * g_last_exp
//             + sum_{lt=0..Lt-1} kdec[k, lt] @ v_new[lt]      (FP32 SFPU mul + add)
//
// All dims (h, dv, nb, Bt, Lt) and buffer addresses are runtime args -> 1 binary for all B/C/nb.
// Plain noc_async_read / noc_async_write only (zero static VC, zero trid state latched).

#include <cstdint>

#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#define TTMX_NEED_MATMUL 1
#include "tt_compute_compat.h"
#endif

namespace {
constexpr uint32_t kTileBytes = 4096; // FP32 32x32 tile
constexpr uint32_t kDkt = 4;          // Dk = 128 -> 4 tiles
constexpr uint32_t kDvt = 2;          // Dv = 64  -> 2 tiles

// Input CBs (NCRISC -> TRISC)
constexpr uint32_t cb_Sin   = 0;  // 4 tiles
constexpr uint32_t cb_W     = 1;  // Lt * 4 tiles (max 24)
constexpr uint32_t cb_U     = 2;  // Lt tiles (max 6)
constexpr uint32_t cb_qd    = 3;  // Bt * 4 tiles (max 8)
constexpr uint32_t cb_intra = 4;  // Bt * Lt tiles (max 12)
constexpr uint32_t cb_kdec  = 5;  // 4 * Lt tiles (max 24)
constexpr uint32_t cb_gl    = 6;  // 1 tile (scalar broadcast)

// Internal TRISC CBs
constexpr uint32_t cb_Sa    = 16; // 4 tiles (ping-pong state, UnpackToDestFp32)
constexpr uint32_t cb_Sb    = 17; // 4 tiles (ping-pong state, UnpackToDestFp32)
constexpr uint32_t cb_vnew  = 18; // Lt tiles (matmul operand, Default)
constexpr uint32_t cb_tmp   = 19; // 4 tiles (scratch, UnpackToDestFp32)
constexpr uint32_t cb_Smm   = 20; // 4 tiles (S copy for matmul operand, Default)
constexpr uint32_t cb_otmp  = 21; // Bt tiles (o_inter scratch, UnpackToDestFp32)

// Output CBs (TRISC -> BRISC)
constexpr uint32_t cb_Oout  = 24; // Bt tiles (max 2)
constexpr uint32_t cb_Sout  = 25; // 4 tiles
} // namespace

#if defined(COMPILE_FOR_NCRISC)
void kernel_main() {
    const uint32_t h          = get_arg_val<uint32_t>(0);
    const uint32_t dv         = get_arg_val<uint32_t>(1);
    const uint32_t nb         = get_arg_val<uint32_t>(2);
    const uint32_t Bt         = get_arg_val<uint32_t>(3);
    const uint32_t Lt         = get_arg_val<uint32_t>(4);
    const uint32_t addr_U     = get_arg_val<uint32_t>(5);
    const uint32_t addr_W     = get_arg_val<uint32_t>(6);
    const uint32_t addr_qd    = get_arg_val<uint32_t>(7);
    const uint32_t addr_intra = get_arg_val<uint32_t>(8);
    const uint32_t addr_kdec  = get_arg_val<uint32_t>(9);
    const uint32_t addr_gl    = get_arg_val<uint32_t>(10);
    const uint32_t addr_Sin   = get_arg_val<uint32_t>(11);
    // Tiles per row, and the first column, of the tensors that hold U and W. They may be one tensor [U | W].
    const uint32_t u_stride   = get_arg_val<uint32_t>(12);
    const uint32_t w_stride   = get_arg_val<uint32_t>(13);
    const uint32_t w_col0     = get_arg_val<uint32_t>(14);

    constexpr auto a_U     = TensorAccessorArgs<0>();
    constexpr auto a_W     = TensorAccessorArgs<a_U.next_compile_time_args_offset()>();
    constexpr auto a_qd    = TensorAccessorArgs<a_W.next_compile_time_args_offset()>();
    constexpr auto a_intra = TensorAccessorArgs<a_qd.next_compile_time_args_offset()>();
    constexpr auto a_kdec  = TensorAccessorArgs<a_intra.next_compile_time_args_offset()>();
    constexpr auto a_gl    = TensorAccessorArgs<a_kdec.next_compile_time_args_offset()>();
    constexpr auto a_Sin   = TensorAccessorArgs<a_gl.next_compile_time_args_offset()>();

    const auto g_U     = TensorAccessor(a_U, addr_U, kTileBytes);
    const auto g_W     = TensorAccessor(a_W, addr_W, kTileBytes);
    const auto g_qd    = TensorAccessor(a_qd, addr_qd, kTileBytes);
    const auto g_intra = TensorAccessor(a_intra, addr_intra, kTileBytes);
    const auto g_kdec  = TensorAccessor(a_kdec, addr_kdec, kTileBytes);
    const auto g_gl    = TensorAccessor(a_gl, addr_gl, kTileBytes);
    const auto g_Sin   = TensorAccessor(a_Sin, addr_Sin, kTileBytes);

    // 1. Read initial S[h, 0..3, dv] once
    cb_reserve_back(cb_Sin, kDkt);
    const uint32_t s_l1 = get_write_ptr(cb_Sin);
    const uint32_t s_head_base = h * kDkt * kDvt;
    for (uint32_t k = 0; k < kDkt; ++k) {
        noc_async_read(g_Sin.get_noc_addr(s_head_base + k * kDvt + dv), s_l1 + k * kTileBytes, kTileBytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_Sin, kDkt);

    // 2. Stream per-block inputs for b = 0..nb-1
    const uint32_t n_W     = Lt * kDkt;
    const uint32_t n_qd    = Bt * kDkt;
    const uint32_t n_intra = Bt * Lt;
    const uint32_t n_kdec  = kDkt * Lt;

    for (uint32_t b = 0; b < nb; ++b) {
        const uint32_t hb = h * nb + b;

        // W [Lt, 4]
        cb_reserve_back(cb_W, n_W);
        uint32_t w_l1 = get_write_ptr(cb_W);
        for (uint32_t lt = 0; lt < Lt; ++lt) {
            const uint32_t w_row = (hb * Lt + lt) * w_stride + w_col0;
            for (uint32_t k = 0; k < kDkt; ++k) {
                noc_async_read(g_W.get_noc_addr(w_row + k), w_l1 + (lt * kDkt + k) * kTileBytes, kTileBytes);
            }
        }

        // U [Lt, dv]
        cb_reserve_back(cb_U, Lt);
        uint32_t u_l1 = get_write_ptr(cb_U);
        for (uint32_t lt = 0; lt < Lt; ++lt) {
            noc_async_read(g_U.get_noc_addr((hb * Lt + lt) * u_stride + dv), u_l1 + lt * kTileBytes, kTileBytes);
        }

        // q_decay [Bt, 4]
        cb_reserve_back(cb_qd, n_qd);
        uint32_t qd_l1 = get_write_ptr(cb_qd);
        uint32_t qd_base = hb * n_qd;
        for (uint32_t i = 0; i < n_qd; ++i) {
            noc_async_read(g_qd.get_noc_addr(qd_base + i), qd_l1 + i * kTileBytes, kTileBytes);
        }

        // intra [Bt, Lt]
        cb_reserve_back(cb_intra, n_intra);
        uint32_t in_l1 = get_write_ptr(cb_intra);
        uint32_t in_base = hb * n_intra;
        for (uint32_t i = 0; i < n_intra; ++i) {
            noc_async_read(g_intra.get_noc_addr(in_base + i), in_l1 + i * kTileBytes, kTileBytes);
        }

        // k_dec_t [4, Lt]
        cb_reserve_back(cb_kdec, n_kdec);
        uint32_t kd_l1 = get_write_ptr(cb_kdec);
        uint32_t kd_base = hb * n_kdec;
        for (uint32_t i = 0; i < n_kdec; ++i) {
            noc_async_read(g_kdec.get_noc_addr(kd_base + i), kd_l1 + i * kTileBytes, kTileBytes);
        }

        // g_last_exp [1, 1] scalar -> broadcast element [0,0] across full 1024-float tile
        cb_reserve_back(cb_gl, 1);
        uint32_t gl_l1 = get_write_ptr(cb_gl);
        noc_async_read(g_gl.get_noc_addr(hb), gl_l1, kTileBytes);

        noc_async_read_barrier();

        volatile uint32_t* gl_ptr = reinterpret_cast<volatile uint32_t*>(gl_l1);
        const uint32_t g_bits = gl_ptr[0];
        for (uint32_t i = 1; i < 1024; ++i) {
            gl_ptr[i] = g_bits;
        }

        cb_push_back(cb_W, n_W);
        cb_push_back(cb_U, Lt);
        cb_push_back(cb_qd, n_qd);
        cb_push_back(cb_intra, n_intra);
        cb_push_back(cb_kdec, n_kdec);
        cb_push_back(cb_gl, 1);
    }
}

#elif defined(COMPILE_FOR_BRISC)
void kernel_main() {
    const uint32_t h         = get_arg_val<uint32_t>(0);
    const uint32_t dv        = get_arg_val<uint32_t>(1);
    const uint32_t nb        = get_arg_val<uint32_t>(2);
    const uint32_t Bt        = get_arg_val<uint32_t>(3);
    const uint32_t addr_Oout = get_arg_val<uint32_t>(4);
    const uint32_t addr_Sout = get_arg_val<uint32_t>(5);

    constexpr auto a_Oout = TensorAccessorArgs<0>();
    constexpr auto a_Sout = TensorAccessorArgs<a_Oout.next_compile_time_args_offset()>();
    const auto g_Oout = TensorAccessor(a_Oout, addr_Oout, kTileBytes);
    const auto g_Sout = TensorAccessor(a_Sout, addr_Sout, kTileBytes);

    // 1. Write O_out[h, b, 0..Bt-1, dv] per block
    for (uint32_t b = 0; b < nb; ++b) {
        cb_wait_front(cb_Oout, Bt);
        const uint32_t o_l1 = get_read_ptr(cb_Oout);
        const uint32_t o_base = (h * nb + b) * Bt * kDvt;
        for (uint32_t bt = 0; bt < Bt; ++bt) {
            noc_async_write(o_l1 + bt * kTileBytes, g_Oout.get_noc_addr(o_base + bt * kDvt + dv), kTileBytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_Oout, Bt);
    }

    // 2. Write final S_out[h, 0..3, dv]
    cb_wait_front(cb_Sout, kDkt);
    const uint32_t s_l1 = get_read_ptr(cb_Sout);
    const uint32_t s_head_base = h * kDkt * kDvt;
    for (uint32_t k = 0; k < kDkt; ++k) {
        noc_async_write(s_l1 + k * kTileBytes, g_Sout.get_noc_addr(s_head_base + k * kDvt + dv), kTileBytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_Sout, kDkt);
}

#else // TRISC
namespace {
inline void copy_tiles_fp32(uint32_t in_cb, uint32_t out_cb, uint32_t count) {
    cb_reserve_back(out_cb, count);
    ttmx_copy_init(in_cb);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        copy_tile(in_cb, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_cb, i);
        tile_regs_release();
    }
    cb_push_back(out_cb, count);
}
} // namespace

void kernel_main() {
    const uint32_t nb = get_arg_val<uint32_t>(0);
    const uint32_t Bt = get_arg_val<uint32_t>(1);
    const uint32_t Lt = get_arg_val<uint32_t>(2);

    const uint32_t n_W     = Lt * kDkt;
    const uint32_t n_qd    = Bt * kDkt;
    const uint32_t n_intra = Bt * Lt;
    const uint32_t n_kdec  = kDkt * Lt;

    ttmx_compute_hw_startup(cb_Sin, cb_Sa);

    // Load initial S into cb_Sa
    cb_wait_front(cb_Sin, kDkt);
    copy_tiles_fp32(cb_Sin, cb_Sa, kDkt);
    cb_pop_front(cb_Sin, kDkt);

    uint32_t cb_S_cur = cb_Sa;
    uint32_t cb_S_nxt = cb_Sb;

    for (uint32_t b = 0; b < nb; ++b) {
        cb_wait_front(cb_S_cur, kDkt);
        cb_wait_front(cb_W, n_W);
        cb_wait_front(cb_U, Lt);
        cb_wait_front(cb_qd, n_qd);
        cb_wait_front(cb_intra, n_intra);
        cb_wait_front(cb_kdec, n_kdec);
        cb_wait_front(cb_gl, 1);

        // Copy S_cur (UnpackToDestFp32) -> cb_Smm (Default) for matmul_tiles
        ttmx_unary_reinit(cb_S_cur, cb_Smm);
        copy_tiles_fp32(cb_S_cur, cb_Smm, kDkt);
        cb_wait_front(cb_Smm, kDkt);

        // 1. v_new[lt] = U[lt] - sum_{k=0..3} W[lt, k] @ S_cur[k]
        cb_reserve_back(cb_vnew, Lt);
        for (uint32_t lt = 0; lt < Lt; ++lt) {
            ttmx_matmul_init(cb_W, cb_Smm, cb_tmp);
            cb_reserve_back(cb_tmp, 1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < kDkt; ++k) {
                matmul_tiles(cb_W, cb_Smm, lt * kDkt + k, k, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_tmp, 0);
            tile_regs_release();
            cb_push_back(cb_tmp, 1);

            cb_wait_front(cb_tmp, 1);
            ttmx_unary_reinit(cb_U, cb_vnew);
            tile_regs_acquire();
            ttmx_copy_init(cb_U);
            copy_tile(cb_U, lt, 0);
            ttmx_copy_init(cb_tmp);
            copy_tile(cb_tmp, 0, 1);
            sub_binary_tile_init();
            sub_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_vnew, lt);
            tile_regs_release();
            cb_pop_front(cb_tmp, 1);
        }
        cb_push_back(cb_vnew, Lt);
        cb_wait_front(cb_vnew, Lt);

        // 2a. o_inter[bt] = qd[bt, :] @ S_cur -> cb_otmp
        cb_reserve_back(cb_otmp, Bt);
        ttmx_matmul_init(cb_qd, cb_Smm, cb_otmp);
        tile_regs_acquire();
        for (uint32_t bt = 0; bt < Bt; ++bt) {
            for (uint32_t k = 0; k < kDkt; ++k) {
                matmul_tiles(cb_qd, cb_Smm, bt * kDkt + k, k, bt);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t bt = 0; bt < Bt; ++bt) {
            pack_tile(bt, cb_otmp, bt);
        }
        tile_regs_release();
        cb_push_back(cb_otmp, Bt);
        cb_wait_front(cb_otmp, Bt);

        // 2b. o_intra[bt] = intra[bt, :] @ v_new -> cb_tmp[0..Bt-1]
        cb_reserve_back(cb_tmp, Bt);
        ttmx_matmul_init(cb_intra, cb_vnew, cb_tmp);
        tile_regs_acquire();
        for (uint32_t bt = 0; bt < Bt; ++bt) {
            for (uint32_t lt = 0; lt < Lt; ++lt) {
                matmul_tiles(cb_intra, cb_vnew, bt * Lt + lt, lt, bt);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t bt = 0; bt < Bt; ++bt) {
            pack_tile(bt, cb_tmp, bt);
        }
        tile_regs_release();
        cb_push_back(cb_tmp, Bt);
        cb_wait_front(cb_tmp, Bt);

        // 2c. o_b[bt] = o_inter[bt] + o_intra[bt] (FP32 SFPU add) -> cb_Oout
        cb_reserve_back(cb_Oout, Bt);
        ttmx_unary_reinit(cb_otmp, cb_Oout);
        for (uint32_t bt = 0; bt < Bt; ++bt) {
            tile_regs_acquire();
            ttmx_copy_init(cb_otmp);
            copy_tile(cb_otmp, bt, 0);
            ttmx_copy_init(cb_tmp);
            copy_tile(cb_tmp, bt, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_Oout, bt);
            tile_regs_release();
        }
        cb_push_back(cb_Oout, Bt);
        cb_pop_front(cb_otmp, Bt);
        cb_pop_front(cb_tmp, Bt);
        cb_pop_front(cb_Smm, kDkt);

        // 3. S_upd[k] = kdec[k, :] @ v_new -> cb_tmp[0..3]
        cb_reserve_back(cb_tmp, kDkt);
        ttmx_matmul_init(cb_kdec, cb_vnew, cb_tmp);
        tile_regs_acquire();
        for (uint32_t k = 0; k < kDkt; ++k) {
            for (uint32_t lt = 0; lt < Lt; ++lt) {
                matmul_tiles(cb_kdec, cb_vnew, k * Lt + lt, lt, k);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < kDkt; ++k) {
            pack_tile(k, cb_tmp, k);
        }
        tile_regs_release();
        cb_push_back(cb_tmp, kDkt);
        cb_wait_front(cb_tmp, kDkt);

        // 4. S_nxt[k] = S_cur[k] * gl + S_upd[k] (FP32 SFPU mul + add)
        cb_reserve_back(cb_S_nxt, kDkt);
        ttmx_unary_reinit(cb_S_cur, cb_S_nxt);
        for (uint32_t k = 0; k < kDkt; ++k) {
            tile_regs_acquire();
            ttmx_copy_init(cb_S_cur);
            copy_tile(cb_S_cur, k, 0);
            ttmx_copy_init(cb_gl);
            copy_tile(cb_gl, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            ttmx_copy_init(cb_tmp);
            copy_tile(cb_tmp, k, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_S_nxt, k);
            tile_regs_release();
        }
        cb_push_back(cb_S_nxt, kDkt);

        cb_pop_front(cb_tmp, kDkt);
        cb_pop_front(cb_vnew, Lt);
        cb_pop_front(cb_W, n_W);
        cb_pop_front(cb_U, Lt);
        cb_pop_front(cb_qd, n_qd);
        cb_pop_front(cb_intra, n_intra);
        cb_pop_front(cb_kdec, n_kdec);
        cb_pop_front(cb_gl, 1);
        cb_pop_front(cb_S_cur, kDkt);

        uint32_t sw = cb_S_cur;
        cb_S_cur = cb_S_nxt;
        cb_S_nxt = sw;
    }

    // Push final S to BRISC
    cb_wait_front(cb_S_cur, kDkt);
    ttmx_unary_reinit(cb_S_cur, cb_Sout);
    copy_tiles_fp32(cb_S_cur, cb_Sout, kDkt);
    cb_pop_front(cb_S_cur, kDkt);
}
#endif
