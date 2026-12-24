// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Host stand-in for dataflow-only programs (BRISC/NCRISC kernels without semaphores). A generated main (see
// test_dsa_topk_cpu.py) includes each kernel with its compile-time arguments and calls it once per core. Tensors are
// byte arrays addressed by tag; every transfer must stay inside its tensor and inside one circular buffer. Pages lie in
// turn on 8 banks, as in interleaved DRAM. A read arrives only at the next read barrier, and a write takes its data only
// when the kernel waits for writes, so that a kernel that does not wait gives wrong results.
#pragma once
#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace sim {
constexpr uint32_t kL1Bytes = 2 << 20;
std::vector<std::vector<uint8_t>> tensors;
std::vector<uint32_t> args;
uint32_t l1, cb_base[32], cb_bytes[32];
uint64_t bytes_read;
constexpr uint32_t kBanks = 8;
uint64_t page_of[256];
struct Transfer { uint64_t noc; uint32_t l1, bytes; };
std::vector<Transfer> reads, writes;

[[noreturn]] inline void fail(const char* what, uint64_t a = 0, uint64_t b = 0) {
    std::fprintf(stderr, "FAIL %s (%llu, %llu)\n", what, (unsigned long long)a, (unsigned long long)b);
    std::exit(1);
}
inline void setup() {
    void* p = mmap(nullptr, kL1Bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) fail("mmap");
    l1 = uint32_t(uintptr_t(p));
}
/// Lays out the buffers of a program with a gap after each, and fills L1 with old data.
inline void buffers(const std::vector<std::pair<int, uint32_t>>& sizes) {
    std::memset(reinterpret_cast<void*>(uintptr_t(l1)), 0xA5, kL1Bytes);
    std::memset(cb_bytes, 0, sizeof cb_bytes);
    uint32_t at = l1;
    for (auto [i, bytes] : sizes) cb_base[i] = at, cb_bytes[i] = bytes, at += bytes + 4096;
    if (at > l1 + kL1Bytes) fail("L1 is full", at - l1);
}
/// tag (8 bits), bank (8 bits), offset in the bank -> place in the tensor.
inline uint64_t noc_address(uint64_t tag, uint64_t page) { return tag << 48 | (page % kBanks) << 40 | page / kBanks * page_of[tag]; }
/// No kernel may have written past the end of a buffer.
inline void check_gaps() {
    if (!reads.empty() || !writes.empty()) fail("the kernel ended with transfers under way", reads.size(), writes.size());
    for (int i = 0; i < 32; ++i)
        for (uint32_t j = 0; cb_bytes[i] && j < 4096; ++j)
            if (reinterpret_cast<uint8_t*>(uintptr_t(cb_base[i] + cb_bytes[i]))[j] != 0xA5) fail("write past buffer", i, j);
}
inline uint8_t* access(uint64_t noc, uint32_t address, uint32_t bytes) {
    auto& t = tensors.at(noc >> 48);
    const uint64_t page = page_of[noc >> 48], bank = noc >> 40 & 0xFF, offset = noc & 0xFFFFFFFFFF;
    if (!page || bank >= kBanks || offset % page + bytes > page) fail("access across pages", noc >> 48, offset);
    const uint64_t at = (offset / page * kBanks + bank) * page + offset % page;
    if (at + bytes > t.size()) fail("access outside a tensor", noc >> 48, at);
    for (int i = 0; i < 32; ++i)
        if (address >= cb_base[i] && address + bytes <= cb_base[i] + cb_bytes[i]) return t.data() + at;
    fail("access outside the buffers", address - l1, bytes);
}
}  // namespace sim

#define tt_l1_ptr
template <class T> T get_arg_val(int i) { return sim::args.at(i); }
namespace tt { namespace CBIndex { enum { c_0, c_1, c_2, c_3, c_4, c_5, c_6, c_7, c_8, c_9, c_10 }; } }
inline uint32_t get_write_ptr(uint32_t cb) {
    return sim::cb_bytes[cb] ? sim::cb_base[cb] : 0;  // some kernels ask for buffers that only another stage uses
}
namespace tensor_accessor { template <bool> int make_interleaved_dspec() { return 0; } }
struct TensorAccessor {
    uint64_t tag, page;
    TensorAccessor(int, uint32_t address, uint32_t bytes) : tag(address), page((bytes + 63) & ~63u) { sim::page_of[tag] = page; }
    uint64_t get_noc_addr(uint32_t id) const { return sim::noc_address(tag, id); }
};
template <int N> struct TensorAccessorArgs {
    static constexpr int next_compile_time_args_offset() { return N + 1; }
    constexpr operator int() const { return 0; }
};
inline void cb_reserve_back(uint32_t, uint32_t) {}
inline uint64_t get_noc_addr(uint32_t page, const TensorAccessor& t) { return sim::noc_address(t.tag, page); }
inline void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {
    sim::access(from, to, bytes);
    sim::reads.push_back({from, to, bytes});
    sim::bytes_read += bytes;
}
#define NUM_DRAM_BANKS 8
inline uint64_t read_state;
inline uint32_t read_state_bytes;
inline void noc_async_read_one_packet_set_state(uint64_t from, uint32_t bytes) { read_state = from, read_state_bytes = bytes; }
inline void noc_async_read_one_packet_with_state(uint32_t from, uint32_t to) {
    noc_async_read((read_state & ~0xFFFFFFFFull) | from, to, read_state_bytes);
}
inline void noc_async_write(uint32_t from, uint64_t to, uint32_t bytes) {
    sim::access(to, from, bytes);
    sim::writes.push_back({to, from, bytes});
}
inline void noc_async_read_barrier() {
    for (auto& t : sim::reads) std::memcpy(reinterpret_cast<void*>(uintptr_t(t.l1)), sim::access(t.noc, t.l1, t.bytes), t.bytes);
    sim::reads.clear();
}
inline void noc_async_writes_flushed() {
    for (auto& t : sim::writes) std::memcpy(sim::access(t.noc, t.l1, t.bytes), reinterpret_cast<void*>(uintptr_t(t.l1)), t.bytes);
    sim::writes.clear();
}
inline void noc_async_write_barrier() { noc_async_writes_flushed(); }
