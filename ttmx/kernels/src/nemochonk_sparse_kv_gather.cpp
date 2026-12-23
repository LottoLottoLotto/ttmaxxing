// SPDX-License-Identifier: Apache-2.0
// LC1 Unified Sparse KV Gather + Mask Kernel (Dual-RISC: BRISC gathers K + mask, NCRISC gathers V in parallel!).
//
// Gathers K_eff <= 2048 selected rows per lane b in 0..B-1 from paged KV caches directly into
// contiguous [1, B, K, 256] BF16 TILE_LAYOUT tensors + [1, B, 1, K] FP32 TILE_LAYOUT mask
// (0.0 for j < K_eff, -1e9 for j >= K_eff) so exact FP32 MQA runs in O(2048) even at 262K!
//
// Dual-RISC parallelism (ZERO shared state, disjoint CBs):
//   - BRISC  gathers K (CBs 0, 2, 3, 4, 5, 6) and writes FP32 mask_out.
//   - NCRISC gathers V (CBs 1, 7, 8, 9, 10) in 100% parallel -> ~2x faster sparse gather!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kBf16TileBytes = 2048;
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kHeadDimTiles  = 8;     // 256 / 32 = 8 tiles
constexpr uint32_t kNeg1e9Bits    = 0xCE6E6B28u;  // -1e9f IEEE-754

static inline uint32_t bf16_face0_off(uint32_t r) {
    return ((r >= 16u) ? 1024u : 0u) + (r & 15u) * 32u;
}
static inline uint32_t bf16_face1_off(uint32_t r) {
    return ((r >= 16u) ? 1536u : 512u) + (r & 15u) * 32u;
}
}  // namespace

void kernel_main() {
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t kMaxK         = get_compile_time_arg_val(0);
    constexpr uint32_t kMaxBlocks    = get_compile_time_arg_val(1);
    constexpr uint32_t kPtStride     = get_compile_time_arg_val(2);
    constexpr bool k_is_dram         = get_compile_time_arg_val(3) == 1;
    constexpr bool v_is_dram         = get_compile_time_arg_val(4) == 1;
    constexpr bool idx_is_dram       = get_compile_time_arg_val(5) == 1;
    constexpr bool len_is_dram       = get_compile_time_arg_val(6) == 1;
    constexpr bool pt_is_dram        = get_compile_time_arg_val(7) == 1;
    constexpr bool kout_is_dram      = get_compile_time_arg_val(8) == 1;
    constexpr bool vout_is_dram      = get_compile_time_arg_val(9) == 1;
    constexpr bool mask_is_dram      = get_compile_time_arg_val(10) == 1;
    constexpr bool kDirectPos        = get_compile_time_arg_val(11) == 1;
    constexpr uint32_t kBTotal       = get_compile_time_arg_val(12);
    constexpr bool kWindow           = get_compile_time_arg_val(13) == 1;  // with kDirectPos: beyond kMaxK rows, the last ones

    const uint32_t k_addr     = get_arg_val<uint32_t>(0);
    const uint32_t v_addr     = get_arg_val<uint32_t>(1);
    const uint32_t idx_addr   = get_arg_val<uint32_t>(2);
    const uint32_t len_addr   = get_arg_val<uint32_t>(3);
    const uint32_t pt_addr    = get_arg_val<uint32_t>(4);
    const uint32_t kout_addr  = get_arg_val<uint32_t>(5);
    const uint32_t vout_addr  = get_arg_val<uint32_t>(6);
    const uint32_t mask_addr  = get_arg_val<uint32_t>(7);
    const uint32_t unit_begin = get_arg_val<uint32_t>(8);
    const uint32_t unit_end   = get_arg_val<uint32_t>(9);
    const uint32_t K_tiles    = get_arg_val<uint32_t>(10);

#if defined(COMPILE_FOR_BRISC)
    const auto kv_acc    = TensorAccessor(tensor_accessor::make_interleaved_dspec<k_is_dram>(),    k_addr,    kBf16TileBytes);
    const auto kvout_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<kout_is_dram>(), kout_addr, kBf16TileBytes);
    const auto mask_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<mask_is_dram>(), mask_addr, kFp32TileBytes);
    const uint32_t kv_buf_base = get_write_ptr(tt::CBIndex::c_0);
    const uint32_t m_buf_base  = get_write_ptr(tt::CBIndex::c_2);
    const uint32_t idx_base    = get_write_ptr(tt::CBIndex::c_3);
    const uint32_t pt_base     = get_write_ptr(tt::CBIndex::c_4);
    const uint32_t len_base    = get_write_ptr(tt::CBIndex::c_5);
    const uint32_t stg_base    = get_write_ptr(tt::CBIndex::c_6);
#else
    const auto kv_acc    = TensorAccessor(tensor_accessor::make_interleaved_dspec<v_is_dram>(),    v_addr,    kBf16TileBytes);
    const auto kvout_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<vout_is_dram>(), vout_addr, kBf16TileBytes);
    const uint32_t kv_buf_base = get_write_ptr(tt::CBIndex::c_1);
    const uint32_t idx_base    = get_write_ptr(tt::CBIndex::c_7);
    const uint32_t pt_base     = get_write_ptr(tt::CBIndex::c_8);
    const uint32_t len_base    = get_write_ptr(tt::CBIndex::c_9);
    const uint32_t stg_base    = get_write_ptr(tt::CBIndex::c_10);
#endif

    const auto idx_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<idx_is_dram>(), idx_addr, kMaxK * 4u);
    const auto len_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<len_is_dram>(), len_addr, kDirectPos ? (kBTotal * 4u) : 64u);
    const auto pt_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<pt_is_dram>(),  pt_addr,  kPtStride * 4u);

    uint32_t cached_lane = 0xFFFFFFFFu;
    uint32_t cached_keff = 0u;
    uint32_t first_row = 0u;  // of the lane's window, a multiple of 64
    const uint32_t* idx_arr = reinterpret_cast<const uint32_t*>(idx_base);
    const uint32_t* pt_arr  = reinterpret_cast<const uint32_t*>(pt_base);
    const uint32_t* len_arr = reinterpret_cast<const uint32_t*>(len_base);

    for (uint32_t u = unit_begin; u < unit_end; ++u) {
        const uint32_t b   = u / K_tiles;
        const uint32_t otr = u - b * K_tiles;
        const uint32_t j0  = otr * 32u;

        if (b != cached_lane) {
            if constexpr (kDirectPos) {
                noc_async_read(get_noc_addr(0, len_acc), len_base, kBTotal * 4u);
                noc_async_read(get_noc_addr(b, pt_acc),  pt_base,  kPtStride * 4u);
                noc_async_read_barrier();
                const int32_t rp = reinterpret_cast<const int32_t*>(len_base)[b];
                uint32_t keff = (rp < 0) ? 0u : (static_cast<uint32_t>(rp) + 1u);
                if constexpr (kWindow) {
                    first_row = (keff > kMaxK) ? ((keff - kMaxK + 63u) & ~63u) : 0u;
                    keff -= first_row;
                }
                if (keff > kMaxK) keff = kMaxK;
                cached_keff = keff;
            } else {
                noc_async_read(get_noc_addr(b, len_acc), len_base, 64u);
                noc_async_read(get_noc_addr(b, idx_acc), idx_base, kMaxK * 4u);
                noc_async_read(get_noc_addr(b, pt_acc),  pt_base,  kPtStride * 4u);
                noc_async_read_barrier();
                uint32_t keff = len_arr[0];
                if (keff > kMaxK) keff = kMaxK;
                cached_keff = keff;
            }
            cached_lane = b;
        }

#if defined(COMPILE_FOR_BRISC)
        // Build and write FP32 mask tile [1, B, 1, K] for column tile `otr`
        uint32_t* m32 = reinterpret_cast<uint32_t*>(m_buf_base);
        for (uint32_t c = 0; c < 16u; ++c) {
            const uint32_t val = (j0 + c < cached_keff) ? 0u : kNeg1e9Bits;
            for (uint32_t r = 0; r < 16u; ++r) {
                m32[r * 16u + c] = val;
                m32[512u + r * 16u + c] = val;
            }
        }
        for (uint32_t c = 0; c < 16u; ++c) {
            const uint32_t val = (j0 + 16u + c < cached_keff) ? 0u : kNeg1e9Bits;
            for (uint32_t r = 0; r < 16u; ++r) {
                m32[256u + r * 16u + c] = val;
                m32[768u + r * 16u + c] = val;
            }
        }
        noc_async_write(m_buf_base, get_noc_addr(b * K_tiles + otr, mask_acc), kFp32TileBytes);
#endif

        if (j0 < cached_keff) {
            const uint32_t n_valid = (j0 + 32u <= cached_keff) ? 32u : (cached_keff - j0);
            if constexpr (kDirectPos) {
                uint32_t log_blk = (first_row + j0) >> 6;
                if (log_blk >= kPtStride) log_blk = kPtStride - 1u;
                uint32_t phys_blk = pt_arr[log_blk];
                if (phys_blk >= kMaxBlocks) phys_blk = kMaxBlocks - 1u;
                const uint32_t src_tr = (j0 & 63u) >> 5;
                const uint32_t base_tile = (phys_blk * 2u + src_tr) * kHeadDimTiles;
                for (uint32_t tc = 0; tc < kHeadDimTiles; ++tc) {
                    noc_async_read(get_noc_addr(base_tile + tc, kv_acc), kv_buf_base + tc * kBf16TileBytes, kBf16TileBytes);
                }
                noc_async_read_barrier();
            } else {
                if (n_valid < 32u) {
                    uint32_t* kb32 = reinterpret_cast<uint32_t*>(kv_buf_base);
                    for (uint32_t i = 0; i < (kHeadDimTiles * kBf16TileBytes) / 4u; ++i) kb32[i] = 0u;
                }
                // Pipeline 2 rows at a time into 2 KB staging (2 * 8 * 128 B = 2048 B) -> 2x fewer NOC barriers!
                for (uint32_t r0 = 0; r0 < n_valid; r0 += 2u) {
                    const uint32_t r_cnt = (r0 + 2u <= n_valid) ? 2u : 1u;
                    uint32_t sub_offs[2];
                    for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                        uint32_t pos = idx_arr[j0 + r0 + ri];
                        uint32_t log_blk = pos >> 6;
                        if (log_blk >= kPtStride) log_blk = kPtStride - 1u;
                        uint32_t phys_blk = pt_arr[log_blk];
                        if (phys_blk >= kMaxBlocks) phys_blk = kMaxBlocks - 1u;
                        const uint32_t src_tr = (pos & 63u) >> 5;
                        const uint32_t src_r  = pos & 31u;
                        const uint32_t src_f0 = bf16_face0_off(src_r);
                        const uint32_t src_f1 = bf16_face1_off(src_r);
                        const uint32_t base_tile = (phys_blk * 2u + src_tr) * kHeadDimTiles;
                        const uint32_t src_f0_al = src_f0 & ~63u;
                        const uint32_t src_f1_al = src_f1 & ~63u;
                        sub_offs[ri] = src_f0 & 63u;
                        const uint32_t r_stg = stg_base + ri * 1024u;
                        for (uint32_t tc = 0; tc < kHeadDimTiles; ++tc) {
                            const uint64_t ka = get_noc_addr(base_tile + tc, kv_acc);
                            noc_async_read(ka + src_f0_al, r_stg + tc * 128u,       64u);
                            noc_async_read(ka + src_f1_al, r_stg + tc * 128u + 64u, 64u);
                        }
                    }
                    noc_async_read_barrier();
                    for (uint32_t ri = 0; ri < r_cnt; ++ri) {
                        const uint32_t r = r0 + ri;
                        const uint32_t dst_f0 = bf16_face0_off(r);
                        const uint32_t dst_f1 = bf16_face1_off(r);
                        const uint32_t r_stg = stg_base + ri * 1024u;
                        const uint32_t so = sub_offs[ri];
                        for (uint32_t tc = 0; tc < kHeadDimTiles; ++tc) {
                            const uint32_t k_dst = kv_buf_base + tc * kBf16TileBytes;
                            const uint32_t* sk0 = reinterpret_cast<const uint32_t*>(r_stg + tc * 128u +       so);
                            const uint32_t* sk1 = reinterpret_cast<const uint32_t*>(r_stg + tc * 128u + 64u + so);
                            uint32_t* dk0 = reinterpret_cast<uint32_t*>(k_dst + dst_f0);
                            uint32_t* dk1 = reinterpret_cast<uint32_t*>(k_dst + dst_f1);
                            for (uint32_t w = 0; w < 8u; ++w) {
                                dk0[w] = sk0[w];
                                dk1[w] = sk1[w];
                            }
                        }
                    }
                }
            }

            const uint32_t out_base_tile = (b * K_tiles + otr) * kHeadDimTiles;
            for (uint32_t tc = 0; tc < kHeadDimTiles; ++tc) {
                noc_async_write(kv_buf_base + tc * kBf16TileBytes, get_noc_addr(out_base_tile + tc, kvout_acc), kBf16TileBytes);
            }
        }
        noc_async_write_barrier();
    }
#endif
}
