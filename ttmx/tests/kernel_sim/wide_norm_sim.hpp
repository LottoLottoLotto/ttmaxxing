// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Runs the reader, compute and writer of a wide norm on the host, each core as three threads. Arithmetic is FP32 and
// rounds to nearest even, as SFPU adds and multiplies and the soft floats of the RISC cores do. The SFPU is modelled by
// its lanes: a vector is 4 rows of the 8 even or odd columns of a face.
//   - every core has its own L1, at the same offsets; other cores are reached through NoC addresses only
//   - pages are filled with NaN when reserved and when popped, so an early or late read shows in the result
//   - a wait that lasts 5 s is reported as a deadlock
#pragma once
#include <sys/mman.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace sim {
constexpr uint32_t kL1 = 1u << 20, kMaxCores = 32, kNan = 0x7FC0DEAD;
extern uint32_t cores;  // 8 in a row
thread_local uint32_t core = 0;
thread_local std::vector<uint32_t> args;
char* l1 = nullptr;                      // all cores' L1, below 4 GB
std::vector<std::vector<uint32_t>> dram;  // tensors, addressed by number

[[noreturn]] inline void fail(const char* what, uint32_t a = 0) {
    std::printf("FAIL %s (%u) on core %u\n", what, a, core);
    std::fflush(stdout);
    std::_Exit(1);
}
template <class F>
void wait(F ready, const char* what, uint32_t a = 0) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready()) {
        if (std::chrono::steady_clock::now() > until) fail(what, a);
        std::this_thread::yield();
    }
}
struct Cb {
    uint32_t offset = 0, page = 0, pages = 0, rd = 0, wr = 0;
    std::atomic<uint32_t> used{0};
};
Cb cbs[kMaxCores][32];
std::atomic<uint32_t> sems[kMaxCores][3];
inline Cb& cb(uint32_t i) { return cbs[core][i]; }
inline uint32_t base(uint32_t c) { return uint32_t(uintptr_t(l1)) + c * kL1; }
inline uint32_t* words(uint32_t address) { return reinterpret_cast<uint32_t*>(uintptr_t(address)); }
inline void poison(Cb& c, uint32_t first, uint32_t n) {
    for (uint32_t i = 0; i < n * c.page / 4; ++i) words(base(core) + c.offset + first * c.page)[i] = kNan;
}
}  // namespace sim

// ---- dataflow ----
#define tt_l1_ptr
#define FORCE_INLINE inline
#define NOC_INDEX 0
template <class T> T get_arg_val(int i) { return sim::args.at(i); }
inline void invalidate_l1_cache() {}
inline void cb_reserve_back(uint32_t i, uint32_t n) {
    auto& c = sim::cb(i);
    if (n > c.pages) sim::fail("reserve is larger than the buffer", i);
    sim::wait([&] { return c.pages - c.used >= n; }, "deadlock in cb_reserve_back", i);
    if (c.wr + n > c.pages) sim::fail("reserved pages cross the end of the buffer", i);
    if (i != 21 && i != 7) sim::poison(c, c.wr, n);  // other cores may have written to these two already
}
inline void cb_push_back(uint32_t i, uint32_t n) {
    auto& c = sim::cb(i);
    c.wr = (c.wr + n) % c.pages;
    if ((c.used += n) > c.pages) sim::fail("push without reserve", i);
}
inline void cb_wait_front(uint32_t i, uint32_t n) {
    auto& c = sim::cb(i);
    if (n > c.pages) sim::fail("wait is larger than the buffer", i);
    sim::wait([&] { return c.used >= n; }, "deadlock in cb_wait_front", i);
}
inline void cb_pop_front(uint32_t i, uint32_t n) {
    auto& c = sim::cb(i);
    if (n > c.used) sim::fail("pop of pages that were not pushed", i);
    sim::poison(c, c.rd, n);
    c.rd = (c.rd + n) % c.pages;
    c.used -= n;
}
inline uint32_t get_write_ptr(uint32_t i) { return sim::base(sim::core) + sim::cb(i).offset + sim::cb(i).wr * sim::cb(i).page; }
inline uint32_t get_read_ptr(uint32_t i) { return sim::base(sim::core) + sim::cb(i).offset + sim::cb(i).rd * sim::cb(i).page; }

namespace tensor_accessor { template <bool> int make_interleaved_dspec() { return 0; } }
struct TensorAccessor {
    uint32_t tensor, page;
    TensorAccessor(int, uint32_t t, uint32_t p) : tensor(t), page(p) {}
};
// NoC addresses: 1 << 63 | tensor << 32 | byte, or 1 << 62 | core << 32 | offset in its L1; 1 << 61: every core
inline uint64_t get_noc_addr(uint32_t page, const TensorAccessor& t) { return 1ull << 63 | uint64_t(t.tensor) << 32 | page * t.page; }
inline uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t l1) { return 1ull << 62 | uint64_t(y * 8 + x) << 32 | (l1 - sim::base(sim::core)); }
inline uint64_t get_noc_multicast_addr(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t l1) { return 1ull << 61 | (l1 - sim::base(sim::core)); }
inline char* sim_target(uint64_t noc, uint32_t bytes) {
    const uint32_t high = uint32_t(noc >> 32) & 0xFFFFFF, low = uint32_t(noc);
    if (noc >> 63) {
        if (low + bytes > sim::dram.at(high).size() * 4) sim::fail("access outside a tensor", high);
        return reinterpret_cast<char*>(sim::dram[high].data()) + low;
    }
    if (high >= sim::cores || low + bytes > sim::kL1) sim::fail("access outside the cores", high);
    if ((low & 15) || (bytes & 15)) sim::fail("write between cores is not aligned", low);
    return sim::l1 + high * size_t(sim::kL1) + low;
}
inline void noc_async_read(uint64_t from, uint32_t l1, uint32_t bytes) { std::memcpy(sim::words(l1), sim_target(from, bytes), bytes); }
inline void noc_async_write(uint32_t l1, uint64_t to, uint32_t bytes) { std::memcpy(sim_target(to, bytes), sim::words(l1), bytes); }
inline void noc_async_write_multicast_loopback_src(uint32_t l1, uint64_t to, uint32_t bytes, uint32_t n) {
    if (n != sim::cores) sim::fail("multicast to another number of cores", n);
    for (uint32_t c = 0; c < n; ++c) std::memcpy(sim::l1 + c * size_t(sim::kL1) + uint32_t(to), sim::words(l1), bytes);
}
inline void noc_async_read_barrier() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void noc_async_write_barrier() { std::atomic_thread_fence(std::memory_order_seq_cst); }
inline void noc_async_atomic_barrier() {}
// The semaphores live at the end of each L1.
inline uint32_t get_semaphore(uint32_t id) { return sim::base(sim::core) + sim::kL1 - 64 + id * 16; }
inline std::atomic<uint32_t>& sim_sem(uint32_t core, uint32_t offset) { return sim::sems[core][(offset - (sim::kL1 - 64)) / 16]; }
template <class P> std::atomic<uint32_t>& sim_sem(P* p) { return sim_sem(sim::core, uint32_t(uintptr_t(p)) - sim::base(sim::core)); }
template <class P> void noc_semaphore_wait(P* p, uint32_t v) { sim::wait([&] { return sim_sem(p) == v; }, "deadlock in noc_semaphore_wait", v); }
template <class P> void noc_semaphore_set(P* p, uint32_t v) { sim_sem(p) = v; }
inline void noc_semaphore_inc(uint64_t to, uint32_t v) { sim_sem(uint32_t(to >> 32) & 0xFFFFFF, uint32_t(to)) += v; }
inline void noc_semaphore_set_multicast_loopback_src(uint32_t from, uint64_t to, uint32_t n) {
    const uint32_t v = sim_sem(sim::core, from - sim::base(sim::core));
    for (uint32_t c = 0; c < n; ++c) sim_sem(c, uint32_t(to)) = v;
}

// ---- compute ----
#define MATH(x) x
#define TRISC_MATH 1
constexpr bool DST_ACCUM_MODE = true;
enum class DstRoundingMode { Default };
enum class VectorMode { None, R, C, RC };
enum class DataFormat { Float32, Float16_b };
namespace sfpi {
struct vFloat {
    float v[32];
    vFloat(float x = 0.0f) { for (auto& e : v) e = x; }
};
inline vFloat operator+(const vFloat& a, const vFloat& b) { vFloat r; for (int i = 0; i < 32; ++i) r.v[i] = a.v[i] + b.v[i]; return r; }
inline vFloat operator*(const vFloat& a, const vFloat& b) { vFloat r; for (int i = 0; i < 32; ++i) r.v[i] = a.v[i] * b.v[i]; return r; }
inline vFloat subvec_shflror1(const vFloat& a) { vFloat r; for (int i = 0; i < 32; ++i) r.v[i] = a.v[(i & ~7) | ((i + 7) & 7)]; return r; }
inline void subvec_transp(vFloat& a, vFloat& b, vFloat& c, vFloat& d, vFloat& e, vFloat& f, vFloat& g, vFloat& h) {
    vFloat* all[8] = {&a, &b, &c, &d, &e, &f, &g, &h};
    for (int s = 0; s < 8; s += 4)
        for (int i = 0; i < 4; ++i)
            for (int j = i + 1; j < 4; ++j)
                for (int k = 0; k < 8; ++k) std::swap(all[s + i]->v[j * 8 + k], all[s + j]->v[i * 8 + k]);
}
struct Dst {
    vFloat reg[4 * 32];
    uint32_t base = 0;
    vFloat& operator[](uint32_t i) { if (base + i >= 128) sim::fail("DEST index out of range", i); return reg[base + i]; }
};
thread_local Dst dst_reg;
}  // namespace sfpi
namespace ckernel::sfpu { struct Converter { static float as_float(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; } }; }

// element i of a tile in memory (4 faces of 16 x 16) <-> vector and lane in DEST
inline std::pair<uint32_t, uint32_t> sim_lane(uint32_t i) {
    const uint32_t face = i / 256, row = i / 16 % 16, col = i % 16;
    return {face * 8 + row / 4 * 2 + col % 2, row % 4 * 8 + col / 2};
}
inline void tile_regs_acquire() { for (auto& r : sfpi::dst_reg.reg) r = sfpi::vFloat(std::nanf("")); }
inline void tile_regs_commit() {}
inline void tile_regs_wait() {}
inline void tile_regs_release() {}
inline void ttmx_compute_hw_startup(uint32_t, uint32_t) {}
inline void ttmx_copy_init(uint32_t) {}
inline void pack_reconfig_data_format(uint32_t, uint32_t) {}
template <uint32_t, uint32_t> void typecast_tile_init() {}
template <uint32_t, uint32_t> void typecast_tile(uint32_t) {}
inline void copy_tile(uint32_t cb, uint32_t tile, uint32_t dst) {
    if (tile >= sim::cb(cb).used) sim::fail("read past the pushed pages", cb);
    const auto* in = reinterpret_cast<const float*>(sim::words(get_read_ptr(cb) + tile * 4096));
    for (uint32_t i = 0; i < 1024; ++i) { const auto [v, l] = sim_lane(i); sfpi::dst_reg.reg[dst * 32 + v].v[l] = in[i]; }
}
inline void pack_tile(uint32_t dst, uint32_t cb, uint32_t tile) {
    auto* out = reinterpret_cast<float*>(sim::words(get_write_ptr(cb) + tile * 4096));
    for (uint32_t i = 0; i < 1024; ++i) { const auto [v, l] = sim_lane(i); out[i] = sfpi::dst_reg.reg[dst * 32 + v].v[l]; }
}
template <class F>
void sim_binary(uint32_t a, uint32_t b, uint32_t o, int steps, VectorMode mode, F f) {
    for (uint32_t face = 0; face < (mode == VectorMode::R ? 2u : 4u); ++face)
        for (int s = 0; s < steps; ++s) {
            auto& r = sfpi::dst_reg.reg;
            const uint32_t i = face * 8 + s;
            r[o * 32 + i] = f(r[a * 32 + i], r[b * 32 + i]);
        }
}
inline void mul_binary_tile_init() {}
inline void add_binary_tile_init() {}
template <bool = true, int S = 8> void mul_binary_tile(uint32_t a, uint32_t b, uint32_t o, VectorMode m = VectorMode::RC) {
    sim_binary(a, b, o, S, m, [](const sfpi::vFloat& x, const sfpi::vFloat& y) { return x * y; });
}
template <DstRoundingMode = DstRoundingMode::Default, bool = true, int S = 8>
void add_binary_tile(uint32_t a, uint32_t b, uint32_t o, VectorMode m = VectorMode::RC) {
    sim_binary(a, b, o, S, m, [](const sfpi::vFloat& x, const sfpi::vFloat& y) { return x + y; });
}
template <class F, class... A>
void _llk_math_eltwise_unary_sfpu_params_(F&& f, uint32_t dst, VectorMode, A... a) {
    sfpi::dst_reg.base = dst * 32;
    f(a...);
    sfpi::dst_reg.base = 0;
}

// ---- run ----
// stdin: number of tensors, their sizes in words, their contents; stdout: the contents afterwards.
inline int sim_run(uint32_t cores_, const std::vector<std::pair<uint32_t, uint32_t>>& buffers, const std::vector<uint32_t>& reader,
                   const std::vector<uint32_t>& compute, const std::vector<uint32_t>& writer, void (*r)(), void (*c)(), void (*w)()) {
    using namespace sim;
    cores = cores_;
    l1 = static_cast<char*>(mmap(nullptr, size_t(kL1) * kMaxCores, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0));
    if (l1 == MAP_FAILED) fail("no memory below 4 GB");
    uint32_t n = 0;
    auto in = [](void* to, size_t bytes) { if (std::fread(to, 1, bytes, stdin) != bytes) fail("short input"); };
    in(&n, 4);
    std::vector<uint32_t> sizes(n);
    in(sizes.data(), n * 4);
    for (uint32_t s : sizes) { dram.emplace_back(s); in(dram.back().data(), s * 4); }
    std::vector<std::thread> threads;
    for (uint32_t id = 0; id < cores; ++id) {
        uint32_t at = 0;
        for (const auto& [i, bytes] : buffers) {
            auto& b = cbs[id][i];
            b.offset = at, b.page = 4096, b.pages = bytes / 4096;
            at += bytes;
        }
        if (at > kL1 - 64) fail("the buffers do not fit");
        for (uint32_t i = 0; i < at / 4; ++i) words(base(id))[i] = kNan;
        sems[id][2] = 1;
        for (const auto& [f, a] : {std::pair{r, &reader}, std::pair{c, &compute}, std::pair{w, &writer}})
            threads.emplace_back([id, f = f, a = a] { core = id; args = *a; if (!args.empty()) args[0] = id; f(); });
    }
    for (auto& t : threads) t.join();
    for (uint32_t id = 0; id < cores; ++id)
        for (uint32_t i = 0; i < 32; ++i)
            if (cbs[id][i].used && i != 21 && i != 22) { core = id; fail("a buffer is not empty at the end", i); }
    for (const auto& t : dram) std::fwrite(t.data(), 4, t.size(), stdout);
    return 0;
}
uint32_t sim::cores = 0;
