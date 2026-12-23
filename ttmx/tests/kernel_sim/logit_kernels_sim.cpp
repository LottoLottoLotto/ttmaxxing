// SPDX-FileCopyrightText: © 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0
//
// Runs a BRISC-only logit kernel (SIM_KERNEL) on the host. Every core is a process whose L1 sits at the same address,
// as on the device, so NoC writes and semaphores between cores behave the same. Reads and writes outside a core's
// buffers, and semaphore waits longer than 10 s, are errors.
// usage: sim <cores> <L1 bytes of CB 0,1,2,3> <output bytes> <runtime args after the core id...>
//   stdin: input tensor bytes (4096-byte tiles); stdout: output tensor bytes; compile-time args come from -DSIM_CT_ARGS
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace sim {
constexpr uintptr_t kL1 = 0x20000000;
constexpr uint32_t kL1Size = 1 << 20, kSems = 64, kIn = 1, kOut = 2;
int core;
uint32_t cb_base[4], l1_end;
uint8_t *all_l1, *input, *output;
size_t input_size, output_size;
std::vector<uint32_t> args;

[[noreturn]] void fail(const char* what, uint64_t a = 0, uint64_t b = 0) {
    std::fprintf(stderr, "FAIL %s (%llu, %llu) on core %d\n", what, (unsigned long long)a, (unsigned long long)b, core);
    std::_Exit(1);
}
void check_l1(uint32_t address, uint32_t bytes) {
    if (address < kL1 || address + bytes > l1_end) fail("L1 access outside the buffers", address - kL1, bytes);
}
constexpr uint32_t ct_args[] = {SIM_CT_ARGS};
}  // namespace sim

#define tt_l1_ptr
#define get_compile_time_arg_val(i) (sim::ct_args[i])
template <class T> T get_arg_val(int i) { return sim::args.at(i); }
void cb_reserve_back(uint32_t, uint32_t) {}
uint32_t get_write_ptr(uint32_t cb) { return sim::cb_base[cb]; }
uint32_t get_semaphore(uint32_t id) { return sim::kL1 + id * 16; }

namespace tensor_accessor { template <bool> int make_interleaved_dspec() { return 0; } }
struct TensorAccessor {
    uint32_t tensor, page;
    TensorAccessor(int, uint32_t address, uint32_t page_bytes) : tensor(address), page(page_bytes) {}
};
// NoC address: kind << 56 | byte offset for tensors, 3 << 56 | core << 32 | L1 address for cores.
uint64_t get_noc_addr(uint32_t page, const TensorAccessor& t) { return uint64_t(t.tensor) << 56 | uint64_t(page) * t.page; }
uint64_t get_noc_addr(uint32_t x, uint32_t y, uint32_t address) { return 3ull << 56 | uint64_t(y * 8 + x) << 32 | address; }

void noc_async_read(uint64_t from, uint32_t l1, uint32_t bytes) {
    const uint64_t offset = from & ((1ull << 56) - 1);
    if (from >> 56 != sim::kIn || offset + bytes > sim::input_size) sim::fail("read outside the input", offset, bytes);
    sim::check_l1(l1, bytes);
    std::memcpy(reinterpret_cast<void*>(uintptr_t(l1)), sim::input + offset, bytes);
}
void noc_async_write(uint32_t l1, uint64_t to, uint32_t bytes) {
    sim::check_l1(l1, bytes);
    const void* from = reinterpret_cast<void*>(uintptr_t(l1));
    if (to >> 56 == 3) {
        sim::check_l1(uint32_t(to), bytes);
        std::memcpy(sim::all_l1 + ((to >> 32) & 0xFFFF) * sim::kL1Size + (uint32_t(to) - sim::kL1), from, bytes);
        return;
    }
    const uint64_t offset = to & ((1ull << 56) - 1);
    if (to >> 56 != sim::kOut || offset + bytes > sim::output_size) sim::fail("write outside the output", offset, bytes);
    std::memcpy(sim::output + offset, from, bytes);
}
void noc_async_read_barrier() {}
void noc_async_write_barrier() { std::atomic_thread_fence(std::memory_order_seq_cst); }
void noc_async_atomic_barrier() {}
void noc_semaphore_inc(uint64_t to, uint32_t n) {
    __atomic_fetch_add(
        reinterpret_cast<uint32_t*>(sim::all_l1 + ((to >> 32) & 0xFFFF) * sim::kL1Size + (uint32_t(to) - sim::kL1)), n,
        __ATOMIC_SEQ_CST);
}
void noc_semaphore_wait(volatile uint32_t* sem, uint32_t value) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (__atomic_load_n(sem, __ATOMIC_SEQ_CST) != value) {
        if (std::chrono::steady_clock::now() > end) sim::fail("semaphore wait timed out", *sem, value);
        sched_yield();
    }
}
void noc_semaphore_set(volatile uint32_t* sem, uint32_t value) { __atomic_store_n(sem, value, __ATOMIC_SEQ_CST); }

#include SIM_KERNEL

uint8_t* shared(size_t bytes, int fd = -1) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, fd < 0 ? MAP_SHARED | MAP_ANONYMOUS : MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) sim::fail("mmap");
    return static_cast<uint8_t*>(p);
}

int main(int argc, char** argv) {
    const int cores = std::atoi(argv[1]);
    uint32_t at = sim::kL1 + sim::kSems;
    for (int i = 0; i < 4; ++i) sim::cb_base[i] = at, at += std::atoi(argv[2 + i]);
    sim::l1_end = at;
    if (at - sim::kL1 > sim::kL1Size) sim::fail("buffers do not fit");
    sim::output_size = std::atoi(argv[6]);
    std::vector<uint8_t> in;
    uint8_t buffer[65536];
    for (size_t n; (n = std::fread(buffer, 1, sizeof buffer, stdin)) > 0;) in.insert(in.end(), buffer, buffer + n);
    sim::input_size = in.size(), sim::input = in.data(), sim::output = shared(sim::output_size);
    const int fd = memfd_create("l1", 0);
    if (fd < 0 || ftruncate(fd, size_t(cores) * sim::kL1Size)) sim::fail("memfd");
    sim::all_l1 = shared(size_t(cores) * sim::kL1Size, fd);
    std::memset(sim::all_l1, 0xA5, size_t(cores) * sim::kL1Size);  // L1 holds old data when a kernel starts
    for (int c = 0; c < cores; ++c) std::memset(sim::all_l1 + size_t(c) * sim::kL1Size, 0, sim::kSems);
    for (int c = 0; c < cores; ++c) {
        if (fork()) continue;
        sim::core = c;
        if (mmap(reinterpret_cast<void*>(sim::kL1), sim::kL1Size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd,
                 off_t(c) * sim::kL1Size) == MAP_FAILED)
            sim::fail("map L1");
        sim::args.push_back(c);
        for (int i = 7; i < argc; ++i) sim::args.push_back(std::strtoul(argv[i], nullptr, 0));
        kernel_main();
        std::_Exit(0);
    }
    int bad = 0;
    for (int status; wait(&status) > 0;) bad |= status;
    if (bad) return 1;
    std::fwrite(sim::output, 1, sim::output_size, stdout);
    return 0;
}
