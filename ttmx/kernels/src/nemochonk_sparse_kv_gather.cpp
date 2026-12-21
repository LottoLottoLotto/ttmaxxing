// SPDX-License-Identifier: Apache-2.0
// LC1 Unified Sparse KV Gather + Mask Kernel (BRISC-only, up to 64 cores, 0 TRISC/SFPU).
//
// Gathers K_eff <= 2048 selected rows per lane b in 0..B-1 from paged KV caches directly into
// contiguous [1, B, K, 256] BF16 TILE_LAYOUT tensors + [1, B, 1, K] FP32 TILE_LAYOUT mask
// (0.0 for j < K_eff, -1e9 for j >= K_eff) so exact FP32 MQA runs in O(2048) even at 262K!
//
// Invariants:
//   - Zero local arrays > 256 B on BRISC (all buffers live in L1 CBs).
//   - All indices read from memory (K_eff, pos, blk) are clamped against compile-time/runtime bounds.
//   - Every lane b is 100% independent -> 0.0 bit-identical across B=1, verify M=2/4, and B=2/4/8!
//   - Plain noc_async_read / noc_async_write only (no static VC, no trid latched).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t kBf16TileBytes = 2048;
constexpr uint32_t kFp32TileBytes = 4096;
constexpr uint32_t kHeadDimTiles  = 8;     // 256 / 32 = 8 tiles
constexpr uint32_t kNeg1e9Bits    = 0xCE6E6B28u;  // -1e9f IEEE-754

// Byte offset of Face 0 (cols 0..15, 32B) and Face 1 (cols 16..31, 32B) for row r in 0..31 of a BF16 tile.
static inline uint32_t bf16_face0_off(uint32_t r) {
    return ((r >= 16u) ? 1024u : 0u) + (r & 15u) * 32u;
}
static inline uint32_t bf16_face1_off(uint32_t r) {
    return ((r >= 16u) ? 1536u : 512u) + (r & 15u) * 32u;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t kMaxK         = get_compile_time_arg_val(0);  // 2048
    constexpr uint32_t kMaxBlocks    = get_compile_time_arg_val(1);  // total physical blocks in k_pool
    constexpr uint32_t kPtStride     = get_compile_time_arg_val(2);  // blocks per lane in page_table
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

    const uint32_t k_addr     = get_arg_val<uint32_t>(0);
    const uint32_t v_addr     = get_arg_val<uint32_t>(1);
    const uint32_t idx_addr   = get_arg_val<uint32_t>(2);
    const uint32_t len_addr   = get_arg_val<uint32_t>(3);
    const uint32_t pt_addr    = get_arg_val<uint32_t>(4);
    const uint32_t kout_addr  = get_arg_val<uint32_t>(5);
    const uint32_t vout_addr  = get_arg_val<uint32_t>(6);
    const uint32_t mask_addr  = get_arg_val<uint32_t>(7);
    const uint32_t unit_begin = get_arg_val<uint32_t>(8);   // work unit = b * K_tiles + otr
    const uint32_t unit_end   = get_arg_val<uint32_t>(9);
    const uint32_t K_tiles    = get_arg_val<uint32_t>(10);  // K / 32 = 64

    const auto k_acc    = TensorAccessor(tensor_accessor::make_interleaved_dspec<k_is_dram>(),    k_addr,    kBf16TileBytes);
    const auto v_acc    = TensorAccessor(tensor_accessor::make_interleaved_dspec<v_is_dram>(),    v_addr,    kBf16TileBytes);
    const auto idx_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<idx_is_dram>(),  idx_addr,  kMaxK * 4u);
    const auto len_acc  = TensorAccessor(tensor_accessor::make_interleaved_dspec<len_is_dram>(),  len_addr,  kDirectPos ? (kBTotal * 4u) : 64u);
    const auto pt_acc   = TensorAccessor(tensor_accessor::make_interleaved_dspec<pt_is_dram>(),   pt_addr,   kPtStride * 4u);
    const auto kout_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<kout_is_dram>(), kout_addr, kBf16TileBytes);
    const auto vout_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<vout_is_dram>(), vout_addr, kBf16TileBytes);
    const auto mask_acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<mask_is_dram>(), mask_addr, kFp32TileBytes);

    const uint32_t k_buf_base = get_write_ptr(tt::CBIndex::c_0);  // 8 x 2048 B = 16 KB
    const uint32_t v_buf_base = get_write_ptr(tt::CBIndex::c_1);  // 8 x 2048 B = 16 KB
    const uint32_t m_buf_base = get_write_ptr(tt::CBIndex::c_2);  // 1 x 4096 B = 4 KB (FP32 mask tile)
    const uint32_t idx_base   = get_write_ptr(tt::CBIndex::c_3);  // kMaxK x 4 B = 8 KB
    const uint32_t pt_base    = get_write_ptr(tt::CBIndex::c_4);  // kPtStride x 4 B
    const uint32_t len_base   = get_write_ptr(tt::CBIndex::c_5);  // 64 B
    const uint32_t stg_base   = get_write_ptr(tt::CBIndex::c_6);  // 32 x 64 B = 2 KB (64B-aligned DRAM read staging)

    uint32_t cached_lane = 0xFFFFFFFFu;
    uint32_t cached_keff = 0u;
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

        // 1. Build and write FP32 mask tile [1, B, 1, K] for column tile `otr` (row 0 of the 32x32 tile;
        //    fill all 32 rows identically so broadcast/add works cleanly!).
        uint32_t* m32 = reinterpret_cast<uint32_t*>(m_buf_base);
        // Face 0 (rows 0..15, cols 0..15) & Face 2 (rows 16..31, cols 0..15)
        for (uint32_t c = 0; c < 16u; ++c) {
            const uint32_t val = (j0 + c < cached_keff) ? 0u : kNeg1e9Bits;
            for (uint32_t r = 0; r < 16u; ++r) {
                m32[r * 16u + c] = val;
                m32[512u + r * 16u + c] = val;
            }
        }
        // Face 1 (rows 0..15, cols 16..31) & Face 3 (rows 16..31, cols 16..31)
        for (uint32_t c = 0; c < 16u; ++c) {
            const uint32_t val = (j0 + 16u + c < cached_keff) ? 0u : kNeg1e9Bits;
            for (uint32_t r = 0; r < 16u; ++r) {
                m32[256u + r * 16u + c] = val;
                m32[768u + r * 16u + c] = val;
            }
        }
        noc_async_write(m_buf_base, get_noc_addr(b * K_tiles + otr, mask_acc), kFp32TileBytes);

        // 2. Gather K & V rows if any row in [j0, j0+32) is active (< cached_keff)
        if (j0 < cached_keff) {
            const uint32_t n_valid = (j0 + 32u <= cached_keff) ? 32u : (cached_keff - j0);
            if constexpr (kDirectPos) {
                // Fast whole-tile copy for contiguous short-context tile-row [j0..j0+31] (16 NOC reads vs 1024!)
                uint32_t log_blk = j0 >> 6;
                if (log_blk >= kPtStride) log_blk = kPtStride - 1u;
                uint32_t phys_blk = pt_arr[log_blk];
                if (phys_blk >= kMaxBlocks) phys_blk = kMaxBlocks - 1u;
                const uint32_t src_tr = (j0 & 63u) >> 5;
                const uint32_t base_tile = (phys_blk * 2u + src_tr) * kHeadDimTiles;
                for (uint32_t tc = 0; tc < kHeadDimTiles; ++tc) {
                    noc_async_read(get_noc_addr(base_tile + tc, k_acc), k_buf_base + tc * kBf16TileBytes, kBf16TileBytes);
                    noc_async_read(get_noc_addr(base_tile + tc, v_acc), v_buf_base + tc * kBf16TileBytes, kBf16TileBytes);
                }
                noc_async_read_barrier();
            } else {
                // Zero tail rows if partial tile so no NaN/Inf can leak into padded rows
                if (n_valid < 32u) {
                    uint32_t* kb32 = reinterpret_cast<uint32_t*>(k_buf_base);
                    uint32_t* vb32 = reinterpret_cast<uint32_t*>(v_buf_base);
                    for (uint32_t i = 0; i < (kHeadDimTiles * kBf16TileBytes) / 4u; ++i) {
                        kb32[i] = 0u;
                        vb32[i] = 0u;
                    }
                }
                for (uint32_t r = 0; r < n_valid; ++r) {
                    uint32_t pos = idx_arr[j0 + r];
                    uint32_t log_blk = pos >> 6;
                    if (log_blk >= kPtStride) log_blk = kPtStride - 1u;
                    uint32_t phys_blk = pt_arr[log_blk];
                    if (phys_blk >= kMaxBlocks) phys_blk = kMaxBlocks - 1u;
                    const uint32_t src_tr = (pos & 63u) >> 5;
                    const uint32_t src_r  = pos & 31u;
                    const uint32_t src_f0 = bf16_face0_off(src_r);
                    const uint32_t src_f1 = bf16_face1_off(src_r);
                    const uint32_t dst_f0 = bf16_face0_off(r);
                    const uint32_t dst_f1 = bf16_face1_off(r);
                    const uint32_t base_tile = (phys_blk * 2u + src_tr) * kHeadDimTiles;

                    const uint32_t src_f0_al = src_f0 & ~63u;
                    const uint32_t src_f1_al = src_f1 & ~63u;
                    const uint32_t sub_off   = src_f0 & 63u;

                    for (uint32_t tc = 0; tc < kHeadDimTiles; ++tc) {
                        const uint32_t st = base_tile + tc;
                        const uint64_t ka = get_noc_addr(st, k_acc);
                        const uint64_t va = get_noc_addr(st, v_acc);
                        const uint32_t s_off = stg_base + tc * 256u;
                        noc_async_read(ka + src_f0_al, s_off +   0u, 64u);
                        noc_async_read(ka + src_f1_al, s_off +  64u, 64u);
                        noc_async_read(va + src_f0_al, s_off + 128u, 64u);
                        noc_async_read(va + src_f1_al, s_off + 192u, 64u);
                    }
                    noc_async_read_barrier();
                    for (uint32_t tc = 0; tc < kHeadDimTiles; ++tc) {
                        const uint32_t s_off = stg_base + tc * 256u;
                        const uint32_t k_dst = k_buf_base + tc * kBf16TileBytes;
                        const uint32_t v_dst = v_buf_base + tc * kBf16TileBytes;
                        const uint32_t* sk0 = reinterpret_cast<const uint32_t*>(s_off +   0u + sub_off);
                        const uint32_t* sk1 = reinterpret_cast<const uint32_t*>(s_off +  64u + sub_off);
                        const uint32_t* sv0 = reinterpret_cast<const uint32_t*>(s_off + 128u + sub_off);
                        const uint32_t* sv1 = reinterpret_cast<const uint32_t*>(s_off + 192u + sub_off);
                        uint32_t* dk0 = reinterpret_cast<uint32_t*>(k_dst + dst_f0);
                        uint32_t* dk1 = reinterpret_cast<uint32_t*>(k_dst + dst_f1);
                        uint32_t* dv0 = reinterpret_cast<uint32_t*>(v_dst + dst_f0);
                        uint32_t* dv1 = reinterpret_cast<uint32_t*>(v_dst + dst_f1);
                        for (uint32_t w = 0; w < 8u; ++w) {
                            dk0[w] = sk0[w];
                            dk1[w] = sk1[w];
                            dv0[w] = sv0[w];
                            dv1[w] = sv1[w];
                        }
                    }
                }
            }

            const uint32_t out_base_tile = (b * K_tiles + otr) * kHeadDimTiles;
            for (uint32_t tc = 0; tc < kHeadDimTiles; ++tc) {
                noc_async_write(k_buf_base + tc * kBf16TileBytes, get_noc_addr(out_base_tile + tc, kout_acc), kBf16TileBytes);
                noc_async_write(v_buf_base + tc * kBf16TileBytes, get_noc_addr(out_base_tile + tc, vout_acc), kBf16TileBytes);
            }
        }
        noc_async_write_barrier();
    }
}
