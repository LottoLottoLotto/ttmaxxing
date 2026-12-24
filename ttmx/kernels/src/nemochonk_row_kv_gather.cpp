// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Gathers KV rows of up to 32 lanes from a row-major BF16 pool, in which every row of 256 values is one page, into tiles
// [1, B, K, 256], and writes the FP32 mask [1, B, 1, K]: 0 for a lane's rows, -1e9 behind them.
//
// A unit of work is one tile row of one lane: 32 rows of K and of V. NCRISC reads them, side by side, and is always one unit
// ahead; compute turns them into 16 tiles, the first 8 of K; BRISC writes these and the mask. Compute takes every unit, also
// one without rows, whose tiles are not written.
//
// Which rows: with kDirect the lane's rows 0 to its position, all rows of a tile row that has one of them, cut off after
// kMaxRows, or with kWindow the last ones, from a multiple of 64 on. Else the rows in its ascending list, and zeros behind
// them in the last tile row. A core reads only those parts of the lists and block tables that it needs.
#include <cstdint>
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif

namespace {
constexpr uint32_t cb_rows = 0, cb_tiles = 1, cb_list = 2, cb_table = 3, cb_count = 4, cb_mask = 5, cb_count_w = 6;
constexpr uint32_t kTiles = 16;           // of a unit: 8 of K, 8 of V
constexpr uint32_t kRow = 512;            // bytes of a row of K or V
constexpr uint32_t kUnitBytes = 32 * 2 * kRow;
constexpr uint32_t kTile = 2048;
}  // namespace

#if !defined(COMPILE_FOR_TRISC)
struct Lane { uint32_t rows, first; };  // the lane's rows, and with a window the position of the first

/// `at`: a circular buffer for the page with the lane's position or count.
template <typename Counts>
inline Lane read_lane(const Counts& counts, uint32_t at, uint32_t lane) {
    constexpr uint32_t kMaxRows = get_compile_time_arg_val(0), kLanes = get_compile_time_arg_val(3);
    constexpr bool kDirect = get_compile_time_arg_val(4) == 1, kWindow = get_compile_time_arg_val(5) == 1;
    noc_async_read(get_noc_addr(kDirect ? 0 : lane, counts), at, kDirect ? kLanes * 4 : 64);
    noc_async_read_barrier();
    Lane out{0, 0};
    if constexpr (kDirect) {
        const int32_t position = reinterpret_cast<volatile tt_l1_ptr int32_t*>(at)[lane];
        out.rows = position < 0 ? 0 : static_cast<uint32_t>(position) + 1;
        if constexpr (kWindow) {
            out.first = out.rows > kMaxRows ? (out.rows - kMaxRows + 63) & ~63u : 0;
            out.rows -= out.first;
        }
    } else {
        out.rows = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
    }
    if (out.rows > kMaxRows) out.rows = kMaxRows;
    return out;
}
#endif

void kernel_main() {
#if defined(COMPILE_FOR_TRISC)
    // The buffers are declared as 16-bit integers, and this is the ordinary tilize. For floats the hardware clears -0 and denormals,
    // and the fast tilize scrambles integers.
    const uint32_t units = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_rows, cb_tiles);
    tilize_init(cb_rows, kTiles, cb_tiles);
    for (uint32_t u = 0; u < units; ++u) {
        cb_wait_front(cb_rows, kTiles);
        cb_reserve_back(cb_tiles, kTiles);
        tilize_block(cb_rows, kTiles, cb_tiles);
        cb_push_back(cb_tiles, kTiles);
        cb_pop_front(cb_rows, kTiles);
    }
#else
    constexpr uint32_t kMaxRows = get_compile_time_arg_val(0), kMaxBlocks = get_compile_time_arg_val(1);
    constexpr uint32_t kTableWidth = get_compile_time_arg_val(2), kLanes = get_compile_time_arg_val(3);
    constexpr bool kDirect = get_compile_time_arg_val(4) == 1;
    constexpr uint32_t kLaneUnits = kMaxRows / 32;
    const uint32_t count_addr = get_arg_val<uint32_t>(3);
    const uint32_t begin = get_arg_val<uint32_t>(8), end = get_arg_val<uint32_t>(9);
    const auto counts = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), count_addr, kDirect ? kLanes * 4 : 64);
    uint32_t known = 0xFFFFFFFF;  // the lane that `lane` describes
    Lane lane{0, 0};
#endif

#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t kRoom = 3;  // units in cb_rows
    const auto keys = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(0), kRow);
    const auto values = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(1), kRow);
    const auto lists = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(2), kMaxRows * 4);
    const auto tables = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(4), kTableWidth * 4);
    const uint32_t rows_at = get_write_ptr(cb_rows), list_at = get_write_ptr(cb_list), table_at = get_write_ptr(cb_table);
    const auto* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(list_at);
    const auto* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table_at);

    const auto position = [&](uint32_t j) { return kDirect ? lane.first + j : list[j]; };
    const auto entry = [&](uint32_t pos) { return (pos >> 6) < kTableWidth ? pos >> 6 : kTableWidth - 1; };

    // Asks for the rows of unit u. Nothing else may be under way when the lane changes, since that waits for its tables.
    const auto ask = [&](uint32_t u) {
        const uint32_t b = u / kLaneUnits, j0 = (u - b * kLaneUnits) * 32;
        if (b != known) {
            const uint32_t lane_end = (b + 1) * kLaneUnits, stop = end < lane_end ? end : lane_end;
            uint32_t j1 = j0 + (stop - u) * 32;
            if constexpr (!kDirect) noc_async_read(get_noc_addr(b, lists) + j0 * 4, list_at + j0 * 4, (j1 - j0) * 4);
            lane = read_lane(counts, get_write_ptr(cb_count), b);
            known = b;
            if (j1 > ((lane.rows + 31) & ~31u)) j1 = (lane.rows + 31) & ~31u;
            if constexpr (!kDirect) j1 = j1 < lane.rows ? j1 : lane.rows;  // what is behind the list is garbage
            uint32_t low = kTableWidth - 1, high = 0;
            for (uint32_t j = j0; j < j1; ++j) {
                const uint32_t e = entry(position(j));
                if (e < low) low = e;
                if (e > high) high = e;
            }
            if (j0 < j1) {
                const uint32_t from = (low * 4) & ~63u, to = (high * 4 + 4 + 63) & ~63u;
                noc_async_read(get_noc_addr(b, tables) + from, table_at + from, to - from);
                noc_async_read_barrier();
            }
        }
        if (j0 >= lane.rows) return;
        const uint32_t to = rows_at + (u - begin) % kRoom * kUnitBytes;
        const uint32_t n = kDirect || lane.rows - j0 >= 32 ? 32 : lane.rows - j0;
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t pos = position(j0 + r);
            uint32_t block = table[entry(pos)];
            if (block >= kMaxBlocks) block = kMaxBlocks - 1;
            const uint32_t page = block * 64 + (pos & 63);
            noc_async_read(get_noc_addr(page, keys), to + r * 2 * kRow, kRow);
            noc_async_read(get_noc_addr(page, values), to + r * 2 * kRow + kRow, kRow);
        }
        auto* rest = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to + n * 2 * kRow);
        for (uint32_t i = 0; i < (32 - n) * 2 * kRow / 4; ++i) rest[i] = 0;
    };

    if (begin < end) {
        cb_reserve_back(cb_rows, kTiles);
        ask(begin);
    }
    for (uint32_t u = begin; u < end; ++u) {
        noc_async_read_barrier();
        if (u + 1 < end) {
            cb_reserve_back(cb_rows, 2 * kTiles);  // u, which is not handed over yet, and the next one
            ask(u + 1);
        }
        cb_push_back(cb_rows, kTiles);
    }
#elif defined(COMPILE_FOR_BRISC)
    constexpr uint32_t kMaskTile = 4096, kNone = 3;
    const auto k_out = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(5), kTile);
    const auto v_out = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(6), kTile);
    const auto mask_out = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(7), kMaskTile);
    const uint32_t mask_at = get_write_ptr(cb_mask);
    auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_at);
    uint32_t built = kNone;  // 0: no row counts, 1: all 32 do, 2: some

    for (uint32_t u = begin; u < end; ++u) {
        const uint32_t b = u / kLaneUnits, j0 = (u - b * kLaneUnits) * 32;
        if (b != known) lane = read_lane(counts, get_write_ptr(cb_count_w), b), known = b;
        const uint32_t valid = j0 >= lane.rows ? 0 : lane.rows - j0 < 32 ? lane.rows - j0 : 32;
        const uint32_t kind = valid == 0 ? 0 : valid == 32 ? 1 : 2;
        if (kind != built || kind == 2) {
            for (uint32_t c = 0; c < 32; ++c) {
                const uint32_t value = c < valid ? 0 : 0xCE6E6B28u;  // -1e9
                const uint32_t face = c < 16 ? c : 256 + c - 16;
                for (uint32_t r = 0; r < 16; ++r) mask[face + r * 16] = mask[512 + face + r * 16] = value;
            }
            built = kind;
        }
        noc_async_write(mask_at, get_noc_addr(u, mask_out), kMaskTile);
        cb_wait_front(cb_tiles, kTiles);
        if (valid != 0) {
            const uint32_t from = get_read_ptr(cb_tiles);
            for (uint32_t t = 0; t < 8; ++t) {
                noc_async_write(from + t * kTile, get_noc_addr(u * 8 + t, k_out), kTile);
                noc_async_write(from + (8 + t) * kTile, get_noc_addr(u * 8 + t, v_out), kTile);
            }
        }
        noc_async_writes_flushed();  // before the tiles and the mask are overwritten
        cb_pop_front(cb_tiles, kTiles);
    }
    noc_async_write_barrier();
#endif
}
