// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Runs nemochonk_expert_batches.cpp on the host: BRISC, NCRISC and compute as three threads per core, circular buffers
// as on the device. A tile is one uint32 with wrapping arithmetic, so results only match if every index is right.
// It checks the protocol, not the math of the FPU/SFPU:
//   - no push may cross the end of a buffer, and no write may land outside reserved pages;
//   - pages are poisoned when reserved and when popped, so reading an unwritten or released tile is an error;
//   - a CB call that blocks for 5 s is reported as a deadlock, with the buffer and thread;
//   - every output tile is written exactly once with the expected value, and all buffers end empty.
// usage: sim <weight pages> <workers> <expert of group 0> ...; sizes come from -DSIM_LATENT, -DSIM_HIDDEN, -DSIM_CAP, -DSIM_ROWS
#include <sys/mman.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace sim {
constexpr uint32_t kPoison = 0xDEADBEEF, kBanks = 8, kMaxGroups = 2047, kMetaBytes = 8192, kNumExperts = 512;
constexpr uint32_t kCbs = SIM_ROWS ? 9 : 8;
constexpr uint32_t kTile[9] = {2048, 1088, 64, 64, 4096, 2048, 2048, kMetaBytes, 4096};
enum Tag : uint32_t { X = 1, META, Y, ROUTE, W1, W2 };

thread_local const char* self = "?";
thread_local std::vector<uint32_t> args;
std::vector<uint32_t> groups;                       // expert of each group
std::map<uint32_t, std::pair<uint32_t, int>> y;     // page -> (value, times written)

[[noreturn]] void fail(const char* what, uint32_t a = 0, uint32_t b = 0) {
    std::printf("FAIL %s (%u, %u) in %s\n", what, a, b, self);
    std::fflush(stdout);
    std::_Exit(1);
}

struct Cb {
    uint32_t base = 0, page = 0, pages = 0, rd = 0, wr = 0, used = 0, reserved = 0;
    std::mutex m;
    std::condition_variable cv;
    uint32_t* word(uint32_t p) { return reinterpret_cast<uint32_t*>(uintptr_t(base + p * page)); }
    void poison(uint32_t first, uint32_t n) {
        for (uint32_t i = 0; i < n * page / 4; ++i) word(first)[i] = kPoison;
    }
    template <class F>
    void block(std::unique_lock<std::mutex>& l, F ready, const char* what) {
        if (!cv.wait_for(l, std::chrono::seconds(5), ready)) fail(what, uint32_t(this - cbs()), used);
    }
    static Cb* cbs() { static Cb all[9]; return all; }
};
Cb& cb(uint32_t i) { return Cb::cbs()[i]; }

uint32_t x_value(uint32_t page) { return page * 2654435761u + 1; }
uint32_t route_value(uint32_t group) { return group * 40503u + 7; }
uint32_t weight(uint32_t tag, uint32_t expert, uint32_t row, uint32_t column) {
    return (tag * 97 + expert) * 1000003u + row * 8191u + column * 131u + 5;
}
uint32_t activation(uint32_t v, uint32_t route) { return (v ^ (v >> 7)) * 31u + route; }
}  // namespace sim

// ---- the parts of the device API the kernel uses ----
#define tt_l1_ptr
using uint = unsigned;
constexpr uint32_t get_named_compile_time_arg_val(std::string_view n) {
    return n == "latent_tiles" ? SIM_LATENT : n == "hidden_tiles" ? SIM_HIDDEN : n == "banks" ? sim::kBanks
         : n == "max_batch_groups" ? SIM_CAP : n == "max_groups_ct" ? sim::kMaxGroups
         : n == "num_experts" ? sim::kNumExperts : n == "max_metadata_bytes_ct" ? sim::kMetaBytes
         : n == "rows_out" ? SIM_ROWS : n == "weight_tile_bytes" ? 1088 : throw "unknown compile-time argument";
}
template <class T> T get_arg_val(int i) { return sim::args.at(i); }

void cb_reserve_back(uint32_t i, uint32_t n) {
    auto& c = sim::cb(i);
    if (n > c.pages) sim::fail("reserve is larger than the buffer", i, n);
    std::unique_lock<std::mutex> l(c.m);
    c.block(l, [&] { return c.pages - c.used >= n; }, "deadlock in cb_reserve_back");
    if (c.wr + n > c.pages) sim::fail("reserved pages cross the end of the buffer", i, c.wr);
    c.reserved = n;
    c.poison(c.wr, n);
}
void cb_push_back(uint32_t i, uint32_t n) {
    auto& c = sim::cb(i);
    std::lock_guard<std::mutex> l(c.m);
    if (n != c.reserved) sim::fail("push differs from reserve", i, n);
    c.wr = (c.wr + n) % c.pages;
    c.used += n;
    c.reserved = 0;
    c.cv.notify_all();
}
void cb_wait_front(uint32_t i, uint32_t n) {
    auto& c = sim::cb(i);
    if (n > c.pages) sim::fail("wait is larger than the buffer", i, n);
    std::unique_lock<std::mutex> l(c.m);
    c.block(l, [&] { return c.used >= n; }, "deadlock in cb_wait_front");
    if (c.rd + n > c.pages) sim::fail("waited pages cross the end of the buffer", i, c.rd);
}
void cb_pop_front(uint32_t i, uint32_t n) {
    auto& c = sim::cb(i);
    std::lock_guard<std::mutex> l(c.m);
    if (n > c.used) sim::fail("pop of pages that were not pushed", i, n);
    c.poison(c.rd, n);
    c.rd = (c.rd + n) % c.pages;
    c.used -= n;
    c.cv.notify_all();
}
uint32_t get_write_ptr(uint32_t i) { return sim::cb(i).base + sim::cb(i).wr * sim::cb(i).page; }
uint32_t get_read_ptr(uint32_t i) { return sim::cb(i).base + sim::cb(i).rd * sim::cb(i).page; }
uint32_t read_front(uint32_t i, uint32_t tile, uint32_t element = 0) {
    auto& c = sim::cb(i);
    if (tile >= c.used) sim::fail("read past the pushed pages", i, tile);
    const uint32_t v = c.word(c.rd + tile)[element];
    if (v == sim::kPoison) sim::fail("read of an unwritten or released tile", i, tile);
    return v;
}

template <int N> struct TensorAccessorArgs {
    static constexpr int next_compile_time_args_offset() { return N + 1; }
};
struct TensorAccessor {
    uint32_t tag;
    template <class A> TensorAccessor(A, uint32_t address, uint32_t) : tag(address) {}
};
uint64_t get_noc_addr(uint32_t page, const TensorAccessor& t) { return uint64_t(t.tag) << 48 | page; }
template <bool> uint64_t get_noc_addr_from_bank_id(uint32_t bank, uint32_t address) {
    // Bank addresses are tag << 28 | byte offset.
    return uint64_t(address >> 28) << 48 | uint64_t(bank) << 32 | (address & 0x0FFFFFFF);
}
void noc_async_read(uint64_t from, uint32_t l1, uint32_t bytes) {
    const uint32_t tag = from >> 48, bank = (from >> 32) & 0xFFFF, low = uint32_t(from);
    auto* out = reinterpret_cast<uint32_t*>(uintptr_t(l1));
    if (tag == sim::META) {
        if (l1 != sim::cb(7).base || bytes > sim::kMetaBytes) sim::fail("metadata read out of range", l1, bytes);
        out[0] = sim::groups.size();
        for (size_t g = 0; g < sim::groups.size(); ++g) out[1 + g] = sim::groups[g];
        return;
    }
    const uint32_t id = tag == sim::X ? 0 : tag == sim::ROUTE ? 5 : 1;
    auto& c = sim::cb(id);
    if (l1 < get_write_ptr(id) || l1 + bytes > get_write_ptr(id) + c.reserved * c.page)
        sim::fail("read lands outside the reserved pages", id, l1 - c.base);
    if (tag == sim::X || tag == sim::ROUTE) {
        if (bytes != 2048) sim::fail("bad page size", tag, bytes);
        *out = tag == sim::X ? sim::x_value(low) : sim::route_value(low);
        return;
    }
    // Per bank: expert, then this bank's columns, then the rows of a column (shuffle_for_banks).
    const uint32_t rows = tag == sim::W1 ? SIM_LATENT : SIM_HIDDEN, columns = tag == sim::W1 ? SIM_HIDDEN : SIM_LATENT;
    const uint32_t per_bank = columns / sim::kBanks;
    if (low % 1088 || bytes % 1088) sim::fail("weight read is not whole tiles", low, bytes);
    for (uint32_t i = 0; i < bytes / 1088; ++i) {
        const uint32_t tile = low / 1088 + i, column = tile / rows;
        out[i * 1088 / 4] =
            sim::weight(tag, column / per_bank, tile % rows, bank * per_bank + column % per_bank);
    }
}
void noc_async_write(uint32_t l1, uint64_t to, uint32_t bytes) {
    // A row-major page holds the 4 columns of a block; page * 4 + column is the page of a tiled output.
    constexpr uint32_t tiles = SIM_ROWS ? 4 : 1;
    if (to >> 48 != sim::Y || bytes != tiles * 4096) sim::fail("unexpected write", uint32_t(to >> 48), bytes);
    for (uint32_t i = 0; i < tiles; ++i) {
        const uint32_t v = *reinterpret_cast<uint32_t*>(uintptr_t(l1 + i * 4096));
        if (v == sim::kPoison) sim::fail("output tile was never packed", uint32_t(to), i);
        auto& cell = sim::y[uint32_t(to) * tiles + i];
        cell = {v, cell.second + 1};
    }
}
void noc_async_read_barrier() {}
void noc_async_write_barrier() {}
void noc_async_writes_flushed() {}

uint32_t dest[4];
constexpr bool DST_ACCUM_MODE = true;
#define PACK(...) sim_pack(#__VA_ARGS__)
void sim_pack(std::string_view code) {  // the only pack-thread code that changes DEST is the activation
    if (code.find("calculate_grouped_clamped_relu2") != code.npos) dest[0] = sim::activation(dest[0], dest[1]);
}
void compute_kernel_hw_startup(uint32_t, uint32_t, uint32_t) {}
void deepseek_compute_kernel_init() {}
template <bool = false> void pack_reconfig_data_format(uint32_t) {}
void reconfig_data_format(uint32_t, uint32_t) {}
void ttmx_matmul_init(uint32_t, uint32_t, uint32_t) {}
void ttmx_copy_init(uint32_t) {}
void tile_regs_acquire() { std::memset(dest, 0, sizeof dest); }
void tile_regs_commit() {}
void tile_regs_wait() {}
void tile_regs_release() {}
uint32_t read_tile_value(uint32_t i, uint32_t tile, uint32_t element) { return read_front(i, tile, element); }
void copy_tile(uint32_t i, uint32_t tile, uint32_t dst) { dest[dst] = read_front(i, tile); }
void matmul_tiles(uint32_t a, uint32_t b, uint32_t ia, uint32_t ib, uint32_t dst) {
    dest[dst] = (dest[dst] + ib) * 3 + read_front(a, ia) * read_front(b, ib);  // depends on the order of k
}
template <bool> void pack_tile(uint32_t dst, uint32_t i, uint32_t tile) {
    auto& c = sim::cb(i);
    if (tile >= c.reserved) sim::fail("pack outside the reserved pages", i, tile);
    if (c.word(c.wr + tile)[0] != sim::kPoison) sim::fail("tile packed twice", i, tile);
    c.word(c.wr + tile)[0] = dest[dst];
}

namespace compute_kernel_lib {
// Same buffer calls as the device helper; unwritten tiles of a short batch stay poisoned and must not be written out.
template <uint32_t width, uint32_t in, uint32_t out> void untilize(uint32_t blocks) {
    for (uint32_t b = 0; b < blocks; ++b) {
        cb_wait_front(in, width);
        cb_reserve_back(out, width);
        for (uint32_t i = 0; i < width; ++i) sim::cb(out).word(sim::cb(out).wr + i)[0] = sim::cb(in).word(sim::cb(in).rd + i)[0];
        cb_pop_front(in, width);
        cb_push_back(out, width);
    }
}
}  // namespace compute_kernel_lib

namespace brisc {
#define COMPILE_FOR_BRISC
#include SIM_KERNEL
#undef COMPILE_FOR_BRISC
}  // namespace brisc
namespace ncrisc {
#define COMPILE_FOR_NCRISC
#include SIM_KERNEL
#undef COMPILE_FOR_NCRISC
}  // namespace ncrisc
namespace trisc {
#define COMPILE_FOR_TRISC
#include SIM_KERNEL
#undef COMPILE_FOR_TRISC
}  // namespace trisc

int main(int argc, char** argv) {
    const uint32_t weight_pages = std::atoi(argv[1]), workers = std::atoi(argv[2]);
    for (int i = 3; i < argc; ++i) sim::groups.push_back(std::atoi(argv[i]));
    const uint32_t G = sim::groups.size();
    const uint32_t pages[9] = {SIM_CAP * SIM_LATENT, weight_pages, 1, 1, (SIM_ROWS ? 4 : 2) * SIM_CAP, SIM_CAP,
                               SIM_CAP * SIM_HIDDEN, 1, SIM_CAP * SIM_LATENT / 2};
    void* l1 = mmap(nullptr, 2 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (l1 == MAP_FAILED) sim::fail("mmap");
    for (uint32_t w = 0; w < workers; ++w) {
        uint32_t at = uint32_t(uintptr_t(l1));
        for (uint32_t i = 0; i < sim::kCbs; ++i) {
            auto& c = sim::cb(i);
            c.base = at, c.page = sim::kTile[i], c.pages = pages[i], c.rd = c.wr = c.used = c.reserved = 0;
            at += c.page * c.pages;
            if (i == 8) c.base = sim::cb(0).base;  // shares x's memory, so poisoning one buffer also hits the other
        }
        const auto run = [](const char* name, std::vector<uint32_t> a, void (*kernel)()) {
            sim::self = name, sim::args = std::move(a);
            kernel();
        };
        std::thread b(run, "BRISC", std::vector<uint32_t>{sim::X, sim::META, sim::Y, sim::ROUTE, w, workers, G + 1, 8192},
                      brisc::kernel_main);
        std::thread n(run, "NCRISC", std::vector<uint32_t>{sim::W1 << 28, sim::W2 << 28, w}, ncrisc::kernel_main);
        std::thread t(run, "TRISC", std::vector<uint32_t>{w}, trisc::kernel_main);
        b.join(), n.join(), t.join();
        for (uint32_t i = 0; i < sim::kCbs; ++i)
            if (sim::cb(i).used || sim::cb(i).reserved) sim::fail("buffer not empty at the end", i, sim::cb(i).used);
    }
    if (sim::y.size() != size_t(G) * SIM_LATENT) sim::fail("wrong number of output tiles", sim::y.size(), G * SIM_LATENT);
    for (uint32_t g = 0; g < G; ++g) {
        uint32_t h[SIM_HIDDEN];
        for (uint32_t c = 0; c < SIM_HIDDEN; ++c) {
            uint32_t v = 0;
            for (uint32_t k = 0; k < SIM_LATENT; ++k)
                v = (v + k) * 3 + sim::x_value(g * SIM_LATENT + k) * sim::weight(sim::W1, sim::groups[g], k, c);
            h[c] = sim::activation(v, sim::route_value(g));
        }
        for (uint32_t c = 0; c < SIM_LATENT; ++c) {
            uint32_t v = 0;
            for (uint32_t k = 0; k < SIM_HIDDEN; ++k) v = (v + k) * 3 + h[k] * sim::weight(sim::W2, sim::groups[g], k, c);
            const auto cell = sim::y[g * SIM_LATENT + c];
            if (cell.first != v || cell.second != 1) sim::fail("wrong output tile", g, c);
        }
    }
    std::puts("OK");
}
