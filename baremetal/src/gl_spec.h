// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Muse-Glimmer-1.5-30B model specification, GLQ1 binary weight format,
// and 128-tile hardware-chunked BFP8/BFP4 strip packing + zero-copy reader.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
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

#include "nc_ttq.h"

namespace gl {

constexpr uint32_t kGlqMagic = 0x31514C47u; // "GLQ1"
constexpr uint32_t kGlqVersion = 1u;

// Exact Muse-Glimmer-1.5-30B hyperparameters (verified from config.json & generation_config.json)
constexpr uint32_t kNumLayers = 52u;
constexpr uint32_t kDim = 6656u;          // 416 x 16-row strips = 52 strips/bank
constexpr uint32_t kInter = 19968u;       // 1248 x 16-row strips = 156 strips/bank
constexpr uint32_t kQHeads = 32u;
constexpr uint32_t kKvHeads = 2u;
constexpr uint32_t kGqaGroup = kQHeads / kKvHeads; // 16
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kQDim = kQHeads * kHeadDim;   // 4096 (256 strips = 32/bank)
constexpr uint32_t kKvDim = kKvHeads * kHeadDim; // 256  (16 strips = 2/bank)
constexpr uint32_t kQkvgDim = kQDim + kKvDim + kKvDim + kQDim; // 8704 (544 strips = 68/bank)
constexpr uint32_t kVocabSize = 202048u;
constexpr uint32_t kVocabPadded = 202112u; // 12632 strips = 1579 strips/bank (divisible by 8)

constexpr uint32_t kSlidingWindow = 2048u;
constexpr float kRopeTheta = 500000.0f;
constexpr float kQkScaleFactor = 3.87f;
constexpr float kAttnScale = 0.3420629084110260f; // 3.87 / sqrt(128)
constexpr float kRmsEps = 1e-5f;
constexpr float kPostNormEps = 1e-8f;
constexpr float kOutputMult = 0.19611613513818404f;
constexpr float kLogitSoftcap = 20.0f;
constexpr float kLogitPreScale = kOutputMult / kLogitSoftcap; // 0.009805806756909202f

constexpr uint32_t kBosTokenId = 200000u;
constexpr uint32_t kEosTokenId = 200001u;
constexpr uint32_t kEosTurnTokenId = 200008u;
constexpr uint32_t kPadTokenId = 200018u;

constexpr uint32_t kNumBanks = 8u;

inline constexpr bool is_global_layer(uint32_t layer_idx) {
    return ((layer_idx + 1u) % 4u) == 0u; // Layers 3, 7, 11, ..., 51 (13 global NoPE, 39 SWA RoPE)
}

enum class GlqFormat : uint32_t {
    F32 = 0u,
    BF16 = 1u,
    BFP8_STRIP = 3u,    // 16-row strips, [16 out][16 k] (transpose=1), 128-tile chunked: K * 17 B/strip
    BFP4_STRIP = 4u,    // 16-row strips, [16 out][16 k] (transpose=1), 128-tile chunked: K * 9 B/strip
    BFP4_NT_STRIP = 5u, // 16-row strips, [16 k][16 out] (transpose=0, lossless GPTQ BFP4!): K * 9 B/strip
};

inline uint32_t strip_bytes(uint32_t cols, GlqFormat fmt) {
    return (fmt == GlqFormat::BFP4_STRIP || fmt == GlqFormat::BFP4_NT_STRIP) ? (cols * 9u) : (cols * 17u);
}

struct alignas(64) GlqHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_tensors;
    uint32_t num_layers;
    uint32_t dim;
    uint32_t inter_dim;
    uint32_t vocab_size;
    uint32_t vocab_padded;
    uint32_t attn_fmt;
    uint32_t mlp_fmt;
    uint32_t lmhead_fmt;
    uint32_t flags;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t total_bytes;
    uint64_t reserved;
};
static_assert(sizeof(GlqHeader) == 80u || sizeof(GlqHeader) == 128u);

struct alignas(64) GlqEntry {
    char name[64];
    uint32_t format;
    uint32_t rows;         // logical rows (for mlp_gu interleaved: 2 * kInter = 39936)
    uint32_t cols;         // K dimension
    uint32_t num_strips;   // total 16-row strips (divisible by 8 for bank-striped weights)
    uint32_t strip_bytes;  // bytes per 16-row strip (0 for F32/BF16)
    uint32_t layer_idx;    // 0..51 or 0xFFFFFFFF for global
    uint64_t offset;
    uint64_t size_bytes;
    uint32_t flags;        // bit 0: bank-major layout (all ch0 strips, then ch1 strips, ..., ch7 strips)
    uint32_t pad0;
};
static_assert(sizeof(GlqEntry) == 128u);

constexpr uint32_t kGlqFlagBankMajor = 1u;

inline void unit_rmsnorm_bf16_row(const uint16_t *emb_bf16, uint32_t dim, float *out_f32) {
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < dim; ++i) {
        const float v = nc::bf16_to_fp32(emb_bf16[i]);
        out_f32[i] = v;
        sum_sq += double(v) * double(v);
    }
    const float inv_rms = 1.0f / std::sqrt(float(sum_sq / double(dim)) + kRmsEps);
    for (uint32_t i = 0u; i < dim; ++i) {
        out_f32[i] *= inv_rms;
    }
}

class GlqReader {
  public:
    explicit GlqReader(const std::string &path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open GLQ file: " + path);
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || size_t(st.st_size) < sizeof(GlqHeader)) {
            ::close(fd_);
            throw std::runtime_error("Invalid GLQ file size: " + path);
        }
        file_size_ = size_t(st.st_size);
        pread_exact(0u, &header_, sizeof(header_));
        if (header_.magic != kGlqMagic || header_.version != kGlqVersion) {
            ::close(fd_);
            throw std::runtime_error("Invalid GLQ magic/version in " + path);
        }
        entries_.resize(header_.num_tensors);
        pread_exact(header_.table_offset, entries_.data(), entries_.size() * sizeof(GlqEntry));
        index_.reserve(entries_.size() * 2u);
        for (size_t i = 0u; i < entries_.size(); ++i) {
            index_.emplace(std::string_view(entries_[i].name), i);
        }
    }

    ~GlqReader() {
        if (emb_map_ != nullptr && emb_map_ != MAP_FAILED) {
            ::munmap(emb_map_, emb_map_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    GlqReader(const GlqReader &) = delete;
    GlqReader &operator=(const GlqReader &) = delete;

    const GlqHeader &header() const {
        return header_;
    }

    const std::vector<GlqEntry> &entries() const {
        return entries_;
    }

    const GlqEntry &find(std::string_view name) const {
        const auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("Missing tensor in GLQ: " + std::string(name));
        }
        return entries_[it->second];
    }

    bool has(std::string_view name) const {
        return index_.find(name) != index_.end();
    }

    void read_tensor(const GlqEntry &e, void *dst, bool advise_dontneed = true) const {
        pread_exact(e.offset, dst, e.size_bytes);
        if (advise_dontneed && e.size_bytes >= (1u << 20)) {
            ::posix_fadvise(fd_, off_t(e.offset), off_t(e.size_bytes), POSIX_FADV_DONTNEED);
        }
    }

    void read_bank(const GlqEntry &e, uint32_t bank, void *dst, size_t nbytes, bool advise_dontneed = true) const {
        const uint64_t bank_bytes = e.size_bytes / kNumBanks;
        if (bank >= kNumBanks || nbytes > bank_bytes) {
            throw std::runtime_error("GLQ bank read out of bounds: " + std::string(e.name));
        }
        const uint64_t off = e.offset + uint64_t(bank) * bank_bytes;
        pread_exact(off, dst, nbytes);
        if (advise_dontneed && nbytes >= (1u << 20)) {
            ::posix_fadvise(fd_, off_t(off), off_t(nbytes), POSIX_FADV_DONTNEED);
        }
    }

    std::vector<float> read_f32(std::string_view name) const {
        const GlqEntry &e = find(name);
        if (e.format != uint32_t(GlqFormat::F32)) {
            throw std::runtime_error("Expected F32 tensor: " + std::string(name));
        }
        std::vector<float> v(e.size_bytes / sizeof(float));
        read_tensor(e, v.data(), false);
        return v;
    }

    const uint16_t *mmap_embed_tokens() {
        if (emb_ptr_ != nullptr) {
            return emb_ptr_;
        }
        const GlqEntry &e = find("embed_tokens");
        if (e.format != uint32_t(GlqFormat::BF16) || e.rows != kVocabSize || e.cols != kDim) {
            throw std::runtime_error("Unexpected embed_tokens descriptor in GLQ");
        }
        const uint64_t pg = uint64_t(::sysconf(_SC_PAGESIZE));
        const uint64_t map_off = (e.offset / pg) * pg;
        const uint64_t delta = e.offset - map_off;
        emb_map_bytes_ = size_t(e.size_bytes + delta);
        emb_map_ = ::mmap(nullptr, emb_map_bytes_, PROT_READ, MAP_PRIVATE, fd_, off_t(map_off));
        if (emb_map_ == MAP_FAILED) {
            emb_map_ = nullptr;
            throw std::runtime_error("Failed to mmap embed_tokens from GLQ");
        }
        emb_ptr_ = (const uint16_t *)((const uint8_t *)emb_map_ + delta);
        return emb_ptr_;
    }

  private:
    void pread_exact(uint64_t off, void *dst, size_t nbytes) const {
        auto *p = (uint8_t *)dst;
        size_t done = 0u;
        while (done < nbytes) {
            const ssize_t got = ::pread(fd_, p + done, nbytes - done, off_t(off + done));
            if (got <= 0) {
                throw std::runtime_error("Short pread on GLQ file " + path_);
            }
            done += size_t(got);
        }
    }

    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0u;
    GlqHeader header_{};
    std::vector<GlqEntry> entries_;
    std::unordered_map<std::string_view, size_t> index_;
    void *emb_map_ = nullptr;
    size_t emb_map_bytes_ = 0u;
    const uint16_t *emb_ptr_ = nullptr;
};

} // namespace gl
