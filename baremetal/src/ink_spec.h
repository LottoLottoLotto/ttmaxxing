// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Inkling-2-Mini model specification and INK1 binary weight format (zero-copy mmap reader).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ink {

constexpr uint32_t kInkqMagic = 0x314B4E49u; // "INK1"
constexpr uint32_t kInkqVersion = 1u;

// Exact Inkling-2-Mini hyperparameters (from hf/config.json)
constexpr uint32_t kNumLayers = 24u;
constexpr uint32_t kLoopStart = 6u;
constexpr uint32_t kLoopEnd = 18u;
constexpr uint32_t kLoopNumLayers = kLoopEnd - kLoopStart; // 12
constexpr uint32_t kLoopNumPasses = 3u;
constexpr uint32_t kNumApps = kNumLayers + (kLoopNumPasses - 1u) * kLoopNumLayers; // 48
constexpr uint32_t kAttnResBlockSize = 6u;

constexpr uint32_t kDim = 2304u;             // 144 strips = 18/bank
constexpr uint32_t kNumBanks = 8u;
constexpr uint32_t kDimStrips = kDim / 16u;  // 144
constexpr uint32_t kDimSpb = kDimStrips / kNumBanks; // 18

constexpr uint32_t kVocabSize = 201024u;
constexpr uint32_t kUnpaddedVocab = 200058u;
constexpr uint32_t kVocabPadded = 200064u;   // 12504 strips = 1563/bank (divisible by 128!)
constexpr uint32_t kVocabStrips = kVocabPadded / 16u;
constexpr uint32_t kVocabSpb = kVocabStrips / kNumBanks; // 1563

// Attention geometry (identical head counts/dims for SWA and Full)
constexpr uint32_t kQHeads = 24u;
constexpr uint32_t kKvHeads = 8u;
constexpr uint32_t kGqaGroup = kQHeads / kKvHeads; // 3
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kQDim = kQHeads * kHeadDim;   // 3072 (192 strips = 24/bank)
constexpr uint32_t kKvDim = kKvHeads * kHeadDim; // 1024 (64 strips = 8/bank)
constexpr uint32_t kDRel = 16u;
constexpr uint32_t kRelExtent = 1024u;
constexpr uint32_t kSlidingWindow = 1024u;
constexpr uint32_t kRDim = kQHeads * kDRel;      // 384 (24 strips = 3/bank)
constexpr uint32_t kRSinkDim = 512u;             // 384 (r) + 24 (sink) + 104 pad = 32 strips = 4/bank
constexpr uint32_t kConvK = 4u;
constexpr uint32_t kGateRank = 64u;

// MoE geometry (all 24 layers)
constexpr uint32_t kNumExperts = 128u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kMoeInter = 1152u;            // 72 strips = 9/bank
constexpr uint32_t kMoeGuDim = 2u * kMoeInter;   // 2304 (144 strips = 18/bank)

// Constants
constexpr float kRmsEps = 1e-6f;
constexpr float kQkL2Clip = 22.627416997969522f; // 16 * sqrt(2)
constexpr float kRelL2Clip = 8.0f;
constexpr float kLogScaleFloor = 8192.0f;
constexpr float kLogScaleAlpha = 0.1f;
constexpr float kMlpGateSoftcap = 4.0f;
constexpr float kMlpUpSoftcap = 25.0f;
constexpr float kFinalLogitSoftcap = 30.0f;
constexpr float kRouteScale = 8.0f;
constexpr uint32_t kEosTokenId = 200006u;

inline constexpr bool is_full_attn_layer(uint32_t layer_idx) {
    return (layer_idx == 5u || layer_idx == 11u || layer_idx == 17u || layer_idx == 23u);
}

inline constexpr bool is_loop_layer(uint32_t layer_idx) {
    return (layer_idx >= kLoopStart && layer_idx < kLoopEnd);
}

inline constexpr bool is_block_boundary(uint32_t layer_idx) {
    return (layer_idx % kAttnResBlockSize) == 0u;
}

// App schedule: 48 applications (0..47) -> (layer_idx, pass_idx, cache_slot)
// Pass 0: layers 0..5 (apps 0..5), layers 6..17 pass 0 (apps 6..17)
// Pass 1: layers 6..17 pass 1 (apps 18..29)
// Pass 2: layers 6..17 pass 2 (apps 30..41)
// Post-loop: layers 18..23 (apps 42..47)
struct AppDesc {
    uint32_t layer;
    uint32_t pass;      // 0, 1, or 2
    uint32_t full_slot; // 0..7 if full attn, else UINT32_MAX
    uint32_t swa_slot;  // 0..39 if SWA, else UINT32_MAX
};

inline std::array<AppDesc, kNumApps> make_app_schedule() {
    std::array<AppDesc, kNumApps> sched{};
    uint32_t app = 0u;
    uint32_t full_s = 0u;
    uint32_t swa_s = 0u;
    auto push = [&](uint32_t l, uint32_t p) {
        bool full = is_full_attn_layer(l);
        sched[app++] = AppDesc{l, p, full ? full_s++ : UINT32_MAX, full ? UINT32_MAX : swa_s++};
    };
    for (uint32_t l = 0u; l < kLoopStart; ++l) push(l, 0u);
    for (uint32_t p = 0u; p < kLoopNumPasses; ++p)
        for (uint32_t l = kLoopStart; l < kLoopEnd; ++l) push(l, p);
    for (uint32_t l = kLoopEnd; l < kNumLayers; ++l) push(l, 0u);
    return sched;
}

constexpr uint32_t kNumFullSlots = 8u;  // L5, L11(x3), L17(x3), L23
constexpr uint32_t kNumSwaSlots = 40u;  // 48 - 8 = 40

enum class InkqFormat : uint32_t {
    F32 = 0u,
    BF16 = 1u,
    BF16_STRIP = 2u,    // 16-row strips, [16 out][16 k] (transpose=1): K * 32 B/strip
    BFP8_STRIP = 3u,    // 16-row strips, [16 out][16 k] (transpose=1), 128-tile chunked: K * 17 B/strip
    BFP4_STRIP = 4u,    // 16-row strips, [16 out][16 k] (transpose=1), 128-tile chunked: K * 9 B/strip
    BFP4_NT_STRIP = 5u, // 16-row strips, [16 k][16 out] (transpose=0, lossless GPTQ BFP4): K * 9 B/strip
};

inline uint32_t strip_bytes(uint32_t cols, InkqFormat fmt) {
    if (fmt == InkqFormat::BF16_STRIP) return cols * 32u;
    if (fmt == InkqFormat::BFP4_STRIP || fmt == InkqFormat::BFP4_NT_STRIP) return cols * 9u;
    return cols * 17u;
}

struct InkqHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_tensors;
    uint32_t num_layers;
    uint32_t dim;
    uint32_t num_experts;
    uint32_t moe_inter;
    uint32_t vocab_size;
    uint32_t dense_fmt;
    uint32_t expert_fmt;
    uint32_t lmhead_fmt;
    uint32_t flags;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t total_bytes;
    uint64_t reserved;
};
static_assert(sizeof(InkqHeader) == 80);

struct InkqEntry {
    char name[64];
    uint32_t format;
    uint32_t rows;
    uint32_t cols;
    uint32_t num_strips;
    uint32_t strip_bytes;
    uint32_t layer_idx;
    uint64_t offset;
    uint64_t size;
    uint32_t flags;
    uint32_t pad[3];
};
static_assert(sizeof(InkqEntry) == 120);

class InkqFile {
public:
    InkqFile() = default;
    ~InkqFile() { close(); }
    InkqFile(const InkqFile&) = delete;
    InkqFile& operator=(const InkqFile&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("InkqFile: failed to open " + path);
        struct stat st{};
        if (fstat(fd_, &st) != 0) {
            close();
            throw std::runtime_error("InkqFile: fstat failed for " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        data_ = static_cast<const uint8_t*>(mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (data_ == MAP_FAILED) {
            data_ = nullptr;
            close();
            throw std::runtime_error("InkqFile: mmap failed for " + path);
        }
        if (size_ < sizeof(InkqHeader)) {
            close();
            throw std::runtime_error("InkqFile: file too small");
        }
        std::memcpy(&hdr_, data_, sizeof(InkqHeader));
        if (hdr_.magic != kInkqMagic || hdr_.version != kInkqVersion) {
            close();
            throw std::runtime_error("InkqFile: bad magic or version");
        }
        entries_.resize(hdr_.num_tensors);
        std::memcpy(entries_.data(), data_ + hdr_.table_offset, hdr_.num_tensors * sizeof(InkqEntry));
        by_name_.reserve(hdr_.num_tensors * 2u);
        for (uint32_t i = 0; i < hdr_.num_tensors; ++i) {
            size_t len = strnlen(entries_[i].name, sizeof(entries_[i].name));
            by_name_.emplace(std::string(entries_[i].name, len), i);
        }
    }

    void close() {
        if (data_) {
            munmap(const_cast<uint8_t*>(data_), size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
        entries_.clear();
        by_name_.clear();
    }

    const InkqHeader& header() const { return hdr_; }
    const InkqEntry* find(const std::string& name) const {
        auto it = by_name_.find(name);
        return (it == by_name_.end()) ? nullptr : &entries_[it->second];
    }
    const InkqEntry& require(const std::string& name) const {
        const InkqEntry* e = find(name);
        if (!e) throw std::runtime_error("InkqFile: missing tensor " + name);
        return *e;
    }
    const uint8_t* ptr(const InkqEntry& e) const { return data_ + e.offset; }
    const uint8_t* ptr(const std::string& name) const { return ptr(require(name)); }

private:
    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
    InkqHeader hdr_{};
    std::vector<InkqEntry> entries_;
    std::unordered_map<std::string, uint32_t> by_name_;
};

} // namespace ink
