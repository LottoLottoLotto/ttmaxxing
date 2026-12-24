// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Runs nemochonk_kv_row_append.cpp on the host for one cache. Tensors are byte arrays; every NoC transfer is checked
// for its tensor's bounds, for L1 bounds and for Blackhole's alignment rules (DRAM reads: L1 and DRAM address equal
// modulo 64; writes: modulo 16).
// usage: sim <width in tiles> <rows> <table width> <num blocks> <L1 bytes> <first block> <1 if the cache holds rows of numbers>
//   stdin: source tiles, positions, page table (rows padded to 64 bytes), cache; stdout: the cache afterwards
#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace sim {
enum Tag : uint32_t { SRC = 1, DST, POS, TABLE };
std::vector<uint8_t> tensors[5];
std::vector<uint32_t> args;
uint32_t l1, l1_bytes;
[[noreturn]] void fail(const char* what, uint64_t a = 0, uint64_t b = 0) {
    std::fprintf(stderr, "FAIL %s (%llu, %llu)\n", what, (unsigned long long)a, (unsigned long long)b);
    std::exit(1);
}
}  // namespace sim

#define tt_l1_ptr
template <class T> T get_arg_val(int i) { return sim::args.at(i); }
void cb_reserve_back(uint32_t, uint32_t) {}
uint32_t get_write_ptr(uint32_t) { return sim::l1; }
template <int N> struct TensorAccessorArgs {
    static constexpr int next_compile_time_args_offset() { return N + 1; }
};
namespace tensor_accessor { template <bool> int make_interleaved_dspec() { return 0; } }
struct TensorAccessor {
    uint32_t tag, page;
    template <class A> TensorAccessor(A, uint32_t address, uint32_t bytes) : tag(address), page((bytes + 63) & ~63u) {}
    uint64_t get_noc_addr(uint32_t id) const { return uint64_t(tag) << 48 | uint64_t(id) * page; }
};
uint64_t get_noc_addr(uint32_t id, const TensorAccessor& t) { return t.get_noc_addr(id); }
uint8_t* access(uint64_t noc, uint32_t l1, uint32_t bytes, uint32_t align) {
    auto& t = sim::tensors[noc >> 48];
    const uint64_t at = noc & 0xFFFFFFFFFFFF;
    if (at + bytes > t.size()) sim::fail("access outside a tensor", noc >> 48, at);
    if (l1 < sim::l1 || l1 + bytes > sim::l1 + sim::l1_bytes) sim::fail("access outside the L1 buffer", l1 - sim::l1, bytes);
    if ((at ^ l1) % align) sim::fail("misaligned transfer", at, l1);
    return t.data() + at;
}
void noc_async_read(uint64_t from, uint32_t l1, uint32_t bytes) {
    std::memcpy(reinterpret_cast<void*>(uintptr_t(l1)), access(from, l1, bytes, 64), bytes);
}
void noc_async_write(uint32_t l1, uint64_t to, uint32_t bytes) {
    if (to >> 48 != sim::DST) sim::fail("write to an input", to >> 48);
    std::memcpy(access(to, l1, bytes, 16), reinterpret_cast<void*>(uintptr_t(l1)), bytes);
}
void noc_async_read_barrier() {}
void noc_async_write_barrier() {}

#include SIM_KERNEL

int main(int, char** argv) {
    const uint32_t width = std::atoi(argv[1]), rows = std::atoi(argv[2]), table = std::atoi(argv[3]);
    const uint32_t blocks = std::atoi(argv[4]);
    sim::l1_bytes = std::atoi(argv[5]);
    void* p = mmap(nullptr, sim::l1_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) sim::fail("mmap");
    std::memset(p, 0xA5, sim::l1_bytes);
    sim::l1 = uint32_t(uintptr_t(p));
    const auto pad = [](uint32_t n) { return (n + 63) & ~63u; };
    sim::tensors[sim::SRC].resize(width * 2048);
    sim::tensors[sim::POS].resize(pad(rows * 4));
    sim::tensors[sim::TABLE].resize(rows * pad(table * 4));
    sim::tensors[sim::DST].resize(size_t(blocks) * 2 * width * 2048);
    for (auto t : {sim::SRC, sim::POS, sim::TABLE, sim::DST})
        if (std::fread(sim::tensors[t].data(), 1, sim::tensors[t].size(), stdin) != sim::tensors[t].size())
            sim::fail("short input", t);
    sim::args = {sim::SRC, sim::DST, sim::POS, sim::TABLE, width, rows, table, blocks, uint32_t(std::atoi(argv[6])),
                 uint32_t(std::atoi(argv[7]))};
    kernel_main();
    std::fwrite(sim::tensors[sim::DST].data(), 1, sim::tensors[sim::DST].size(), stdout);
}
