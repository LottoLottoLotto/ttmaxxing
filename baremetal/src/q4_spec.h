// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Qwen4-35B-A3B model specification, Q4Q1 binary weight format, zero-copy reader,
// and Host-RAM INT8 PLE N-gram embedding table (exact match to Qwen4MoeTextNGramEmbedding).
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

namespace q4 {

constexpr uint32_t kQ4qMagic = 0x31513451u; // "Q4Q1"
constexpr uint32_t kQ4qVersion = 1u;

// Exact Qwen4-35B-A3B hyperparameters (from config.json)
constexpr uint32_t kNumLayers = 40u;
constexpr uint32_t kDim = 2048u;            // 128 strips = 16/bank
constexpr uint32_t kHcStreams = 4u;
constexpr uint32_t kHcDim = kDim * kHcStreams; // 8192 (512 strips = 64/bank)
constexpr uint32_t kHcLowRank = 256u;       // 16 strips = 2/bank
constexpr uint32_t kVocabSize = 248320u;    // 15520 strips = 1940/bank (divisible by 8!)
constexpr uint32_t kNumBanks = 8u;

// GDN (Gated DeltaNet) geometry — 30 layers (layer_idx % 4 != 3)
constexpr uint32_t kGdnNumKeyHeads = 16u;
constexpr uint32_t kGdnNumValHeads = 32u;
constexpr uint32_t kGdnHeadDim = 128u;
constexpr uint32_t kGdnConvK = 4u;
constexpr uint32_t kGdnQkvDim = 8192u;     // q(2048) + k(2048) + v(4096)
constexpr uint32_t kGdnZDim = 4096u;
constexpr uint32_t kGdnQkvzDim = 12288u;    // 768 strips = 96/bank
constexpr uint32_t kGdnAbDim = 64u;         // a(32) + b(32) = 4 strips

// Full Attention + QSA geometry — 10 layers (layer_idx % 4 == 3)
constexpr uint32_t kFaQHeads = 16u;
constexpr uint32_t kFaKvHeads = 2u;
constexpr uint32_t kFaGqaGroup = kFaQHeads / kFaKvHeads; // 8
constexpr uint32_t kFaHeadDim = 256u;
constexpr uint32_t kFaRopeDim = 64u;        // partial_rotary_factor = 0.25
constexpr uint32_t kFaQDim = kFaQHeads * kFaHeadDim;     // 4096
constexpr uint32_t kFaKvDim = kFaKvHeads * kFaHeadDim;   // 512
constexpr uint32_t kFaIdxQHeads = 4u;
constexpr uint32_t kFaIdxHeadDim = 128u;
constexpr uint32_t kFaIdxDim = 640u;        // 4*128 + 1*128 = 40 strips = 5/bank
// Merged FA projection: q(4096) + gate(4096) + k(512) + v(512) + idx_qk(640) = 9856 (616 strips = 77/bank)
constexpr uint32_t kFaMergedDim = kFaQDim + kFaQDim + kFaKvDim + kFaKvDim + kFaIdxDim;

// MoE geometry — all 40 layers
constexpr uint32_t kNumExperts = 256u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kMoeInter = 512u;        // 32 strips (interleaved gate_up = 64 strips = 8/bank)
constexpr uint32_t kSharedInter = 512u;

// PLE (layer 1 only)
constexpr uint32_t kPleLayerIdx = 1u;
constexpr uint32_t kPleConvK = 4u;
constexpr uint32_t kPleConvDilation = 3u;
constexpr uint32_t kPleConvHist = (kPleConvK - 1u) * kPleConvDilation; // 9 past tokens

constexpr float kRmsEps = 1e-6f;
constexpr float kRopeTheta = 10000000.0f;
constexpr uint32_t kEosTokenId = 248044u;

inline constexpr bool is_full_attn_layer(uint32_t layer_idx) {
    return ((layer_idx + 1u) % 4u) == 0u; // Layers 3, 7, 11, ..., 39 (10 layers)
}

inline constexpr uint32_t gdn_layer_index(uint32_t layer_idx) {
    return layer_idx - (layer_idx >> 2); // 0..29 for GDN layers
}

inline constexpr uint32_t fa_layer_index(uint32_t layer_idx) {
    return layer_idx >> 2; // 0..9 for FA layers
}

enum class Q4qFormat : uint32_t {
    F32 = 0u,
    BF16 = 1u,
    BF16_STRIP = 2u,    // 16-row strips, [16 out][16 k] (transpose=1): K * 32 B/strip
    BFP8_STRIP = 3u,    // 16-row strips, [16 out][16 k] (transpose=1), 128-tile chunked: K * 17 B/strip
    BFP4_STRIP = 4u,    // 16-row strips, [16 out][16 k] (transpose=1), 128-tile chunked: K * 9 B/strip
    BFP4_NT_STRIP = 5u, // 16-row strips, [16 k][16 out] (transpose=0, lossless GPTQ BFP4): K * 9 B/strip
};

inline uint32_t strip_bytes(uint32_t cols, Q4qFormat fmt) {
    if (fmt == Q4qFormat::BF16_STRIP) return cols * 32u;
    if (fmt == Q4qFormat::BFP4_STRIP || fmt == Q4qFormat::BFP4_NT_STRIP) return cols * 9u;
    return cols * 17u;
}

struct alignas(64) Q4qHeader {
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
static_assert(sizeof(Q4qHeader) == 128u);

struct alignas(64) Q4qEntry {
    char name[64];
    uint32_t format;
    uint32_t rows;
    uint32_t cols;
    uint32_t num_strips;
    uint32_t strip_bytes;
    uint32_t layer_idx;
    uint64_t offset;
    uint64_t size_bytes;
    uint32_t flags; // bit 0: bank-major [8 banks][...]
    uint32_t pad0;
};
static_assert(sizeof(Q4qEntry) == 128u);

constexpr uint32_t kQ4qFlagBankMajor = 1u;

class Q4qReader {
  public:
    explicit Q4qReader(const std::string &path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Cannot open Q4Q file: " + path);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            throw std::runtime_error("Cannot stat Q4Q file: " + path);
        }
        file_size_ = size_t(st.st_size);
        pread_exact(0u, &header_, sizeof(header_));
        if (header_.magic != kQ4qMagic || header_.version != kQ4qVersion) {
            ::close(fd_);
            throw std::runtime_error("Invalid Q4Q header magic/version in " + path);
        }
        entries_.resize(header_.num_tensors);
        pread_exact(header_.table_offset, entries_.data(), entries_.size() * sizeof(Q4qEntry));
        for (size_t i = 0; i < entries_.size(); ++i) {
            index_.emplace(std::string_view(entries_[i].name), i);
        }
    }

    ~Q4qReader() {
        if (emb_map_ != nullptr && emb_map_ != MAP_FAILED) {
            ::munmap(emb_map_, emb_map_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    Q4qReader(const Q4qReader &) = delete;
    Q4qReader &operator=(const Q4qReader &) = delete;

    const Q4qHeader &header() const { return header_; }
    const std::vector<Q4qEntry> &entries() const { return entries_; }

    const Q4qEntry &find(std::string_view name) const {
        const auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("Missing tensor in Q4Q: " + std::string(name));
        }
        return entries_[it->second];
    }

    bool has(std::string_view name) const { return index_.find(name) != index_.end(); }

    void read_tensor(const Q4qEntry &e, void *dst, bool advise_dontneed = true) const {
        pread_exact(e.offset, dst, e.size_bytes);
        if (advise_dontneed && e.size_bytes >= (1u << 20)) {
            ::posix_fadvise(fd_, off_t(e.offset), off_t(e.size_bytes), POSIX_FADV_DONTNEED);
        }
    }

    void read_bank(const Q4qEntry &e, uint32_t bank, void *dst, size_t nbytes, bool advise_dontneed = true) const {
        const uint64_t bank_bytes = e.size_bytes / kNumBanks;
        if (bank >= kNumBanks || nbytes > bank_bytes) {
            throw std::runtime_error("Q4Q bank read out of bounds: " + std::string(e.name));
        }
        const uint64_t off = e.offset + uint64_t(bank) * bank_bytes;
        pread_exact(off, dst, nbytes);
        if (advise_dontneed && nbytes >= (1u << 20)) {
            ::posix_fadvise(fd_, off_t(off), off_t(nbytes), POSIX_FADV_DONTNEED);
        }
    }

    std::vector<float> read_f32(std::string_view name) const {
        const Q4qEntry &e = find(name);
        if (e.format != uint32_t(Q4qFormat::F32)) {
            throw std::runtime_error("Expected F32 tensor: " + std::string(name));
        }
        std::vector<float> v(e.size_bytes / sizeof(float));
        read_tensor(e, v.data(), false);
        return v;
    }

    const uint16_t *mmap_embed_tokens() {
        if (emb_ptr_ != nullptr) return emb_ptr_;
        const Q4qEntry &e = find("embed_tokens");
        if (e.format != uint32_t(Q4qFormat::BF16) || e.rows != kVocabSize || e.cols != kDim) {
            throw std::runtime_error("Unexpected embed_tokens descriptor in Q4Q");
        }
        const uint64_t pg = uint64_t(::sysconf(_SC_PAGESIZE));
        const uint64_t map_off = (e.offset / pg) * pg;
        const uint64_t delta = e.offset - map_off;
        emb_map_bytes_ = size_t(e.size_bytes + delta);
        emb_map_ = ::mmap(nullptr, emb_map_bytes_, PROT_READ, MAP_PRIVATE, fd_, off_t(map_off));
        if (emb_map_ == MAP_FAILED) {
            emb_map_ = nullptr;
            throw std::runtime_error("Failed to mmap embed_tokens from Q4Q");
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
                throw std::runtime_error("Short pread on Q4Q file " + path_);
            }
            done += size_t(got);
        }
    }

    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0u;
    Q4qHeader header_{};
    std::vector<Q4qEntry> entries_;
    std::unordered_map<std::string_view, size_t> index_;
    void *emb_map_ = nullptr;
    size_t emb_map_bytes_ = 0u;
    const uint16_t *emb_ptr_ = nullptr;
};

// Exact Host-RAM INT8 PLE N-gram embedding lookup (<0.02 ms/token, matches Qwen4MoeTextNGramEmbedding).
class HostPleTable {
  public:
    HostPleTable() = default;
    ~HostPleTable() { close(); }
    HostPleTable(const HostPleTable &) = delete;
    HostPleTable &operator=(const HostPleTable &) = delete;

    void init(const std::string &ple_int8_dir, const int64_t mult[3], const int64_t vocab_sizes[16],
              const int64_t offsets[16], bool use_mmap = false) {
        close();
        for (int i = 0; i < 3; ++i) mult_[i] = mult[i];
        for (int i = 0; i < 16; ++i) {
            vocab_sizes_[i] = vocab_sizes[i];
            offsets_[i] = offsets[i];
        }
        const std::string q_path = ple_int8_dir + "/ple_int8.bin";
        const std::string s_path = ple_int8_dir + "/ple_scales.bin";
        struct stat st_q {}, st_s {};
        if (::stat(q_path.c_str(), &st_q) != 0 || ::stat(s_path.c_str(), &st_s) != 0) {
            throw std::runtime_error("Missing ple_int8.bin or ple_scales.bin in " + ple_int8_dir);
        }
        q_bytes_ = size_t(st_q.st_size);
        s_bytes_ = size_t(st_s.st_size);
        total_rows_ = q_bytes_ / 128u;
        if (s_bytes_ != total_rows_ * 2u) {
            throw std::runtime_error("PLE scales size mismatch");
        }
        q_fd_ = ::open(q_path.c_str(), O_RDONLY);
        s_fd_ = ::open(s_path.c_str(), O_RDONLY);
        if (q_fd_ < 0 || s_fd_ < 0) {
            close();
            throw std::runtime_error("Failed to open PLE INT8 files");
        }
        q_map_ = ::mmap(nullptr, q_bytes_, PROT_READ, MAP_PRIVATE | (use_mmap ? 0 : MAP_POPULATE), q_fd_, 0);
        s_map_ = ::mmap(nullptr, s_bytes_, PROT_READ, MAP_PRIVATE | (use_mmap ? 0 : MAP_POPULATE), s_fd_, 0);
        if (q_map_ == MAP_FAILED || s_map_ == MAP_FAILED) {
            close();
            throw std::runtime_error("Failed to mmap PLE INT8 files");
        }
        if (!use_mmap) {
            ::madvise(q_map_, q_bytes_, MADV_WILLNEED);
            ::madvise(s_map_, s_bytes_, MADV_WILLNEED);
        }
        q_ptr_ = (const int8_t *)q_map_;
        s_ptr_ = (const uint16_t *)s_map_;
        ready_ = true;
    }

    void close() {
        if (q_map_ && q_map_ != MAP_FAILED) ::munmap(q_map_, q_bytes_);
        if (s_map_ && s_map_ != MAP_FAILED) ::munmap(s_map_, s_bytes_);
        if (q_fd_ >= 0) ::close(q_fd_);
        if (s_fd_ >= 0) ::close(s_fd_);
        q_map_ = s_map_ = nullptr;
        q_fd_ = s_fd_ = -1;
        q_ptr_ = nullptr;
        s_ptr_ = nullptr;
        ready_ = false;
    }

    bool ready() const { return ready_; }

    static inline float fp16_to_fp32(uint16_t h) {
        const uint32_t s = uint32_t(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x03FFu;
        uint32_t out = 0u;
        if (e == 0u) {
            if (m == 0u) {
                out = s;
            } else {
                e = 1u;
                while ((m & 0x0400u) == 0u) {
                    m <<= 1;
                    --e;
                }
                m &= 0x03FFu;
                out = s | ((e + (127u - 15u)) << 23) | (m << 13);
            }
        } else if (e == 31u) {
            out = s | 0x7F800000u | (m << 13);
        } else {
            out = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
        return std::bit_cast<float>(out);
    }

    // Lookup one token given its 2 preceding tokens (prev2 = t-2, prev1 = t-1; kEosTokenId if before start/EOS).
    // Writes 2048 floats (16 heads x 128 dims) to out_f32.
    void lookup_token(uint32_t prev2, uint32_t prev1, uint32_t cur, float *out_f32) const {
        // Exact match to _shift_right_ignore_eos in ple.py!
        const int64_t t0 = int64_t(cur);
        const int64_t t1 = (cur == kEosTokenId) ? int64_t(kEosTokenId) : int64_t(prev1);
        const int64_t t2 = (cur == kEosTokenId || prev1 == kEosTokenId) ? int64_t(kEosTokenId) : int64_t(prev2);

        const int64_t mix2 = (t0 * mult_[0]) ^ (t1 * mult_[1]);
        const int64_t mix3 = mix2 ^ (t2 * mult_[2]);

        for (int h = 0; h < 16; ++h) {
            const int64_t m = (h < 8) ? mix2 : mix3;
            const int64_t vs = vocab_sizes_[h];
            // Python torch.remainder matches mathematical non-negative modulo!
            int64_t rem = m % vs;
            if (rem < 0) rem += vs;
            const size_t row = size_t(rem + offsets_[h]);
            const float sc = fp16_to_fp32(s_ptr_[row]);
            const int8_t *qr = q_ptr_ + row * 128u;
            float *dst = out_f32 + h * 128;
            for (int d = 0; d < 128; ++d) {
                dst[d] = float(qr[d]) * sc;
            }
        }
    }

  private:
    int64_t mult_[3]{};
    int64_t vocab_sizes_[16]{};
    int64_t offsets_[16]{};
    int q_fd_ = -1, s_fd_ = -1;
    void *q_map_ = nullptr, *s_map_ = nullptr;
    size_t q_bytes_ = 0u, s_bytes_ = 0u, total_rows_ = 0u;
    const int8_t *q_ptr_ = nullptr;
    const uint16_t *s_ptr_ = nullptr;
    bool ready_ = false;
};

} // namespace q4
