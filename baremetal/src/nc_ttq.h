// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// NemoChonk-Nano-95B-A7B-Preview model specification, NCTQ v1 binary format,
// and exact 128-tile hardware-chunked BFP8/BFP4 strip packing & slicing utilities.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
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

#include "requant.h"

namespace nc {

constexpr uint32_t kTtqMagic = 0x5154434Eu; // "NCTQ"
constexpr uint32_t kTtqVersion = 1u;

constexpr const char *kPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
constexpr uint32_t kNumSublayers = 72u;
constexpr uint32_t kNumBlocks = 40u;
constexpr uint32_t kNumGdpBlocks = 32u;
constexpr uint32_t kNumDsaBlocks = 8u;
constexpr uint32_t kNumDenseFfnBlocks = 4u;
constexpr uint32_t kNumMoeBlocks = 28u;

constexpr uint32_t kDim = 3072u;
constexpr uint32_t kNumStreams = 3u;
constexpr uint32_t kVocabSize = 262144u;

// GDP (Gated Delta Product) geometry
constexpr uint32_t kGdpHeads = 24u;
constexpr uint32_t kGdpHeadsPerChip = 6u;
constexpr uint32_t kGdpDk = 128u;
constexpr uint32_t kGdpDv = 64u;
constexpr uint32_t kGdpKhh = 3u;
constexpr uint32_t kGdpConvK = 4u;
constexpr uint32_t kGdpConvCh = kGdpHeads * (kGdpDk + kGdpKhh * kGdpDk + kGdpKhh * kGdpDv); // 16896
constexpr uint32_t kGdpConvChPerChip = kGdpConvCh / 4u;                                     // 4224

// DSA (Sparse MQA + UE8M0 FP8 Lightning Indexer) geometry
constexpr uint32_t kDsaQHeads = 16u;
constexpr uint32_t kDsaQHeadsPerChip = 4u;
constexpr uint32_t kDsaKvHeads = 1u;
constexpr uint32_t kDsaHeadDim = 256u;
constexpr uint32_t kDsaIdxHeads = 4u;
constexpr uint32_t kDsaIdxDim = 128u;
constexpr uint32_t kDsaTopK = 2048u;

// FFN & Latent Shortcut MoE geometry
constexpr uint32_t kDenseInter = 12288u;
constexpr uint32_t kDenseInterPerChip = 3072u;
constexpr uint32_t kSharedInter = 4096u;
constexpr uint32_t kSharedInterPerChip = 1024u;
constexpr uint32_t kNumExperts = 512u;
constexpr uint32_t kTopKExperts = 10u;
constexpr uint32_t kMoeLatentDim = 768u;
constexpr uint32_t kMoeExpertInter = 4096u;
constexpr uint32_t kMoeExpertInterPerChip = 1024u;

constexpr float kMaxForget = 0.1f;
constexpr float kNormEps = 1e-5f;
constexpr float kIdxNormEps = 1e-6f;
constexpr float kClampScale = 16.0f;
constexpr float kRoutedScale = 3.16f;

enum class MixerKind : uint8_t { Gdp = 0, Dsa = 1 };
enum class FfnKind : uint8_t { None = 0, Dense = 1, Moe = 2 };

struct BlockSpec {
    uint32_t block_idx = 0;
    uint32_t mixer_sub = 0;
    uint32_t ffn_sub = 0xFFFFFFFFu;
    MixerKind mixer = MixerKind::Gdp;
    FfnKind ffn = FfnKind::None;
    uint32_t gdp_idx = 0xFFFFFFFFu; // 0..31 if mixer == Gdp
    uint32_t dsa_idx = 0xFFFFFFFFu; // 0..7  if mixer == Dsa
    uint32_t moe_idx = 0xFFFFFFFFu; // 0..27 if ffn == Moe
};

inline std::array<BlockSpec, kNumBlocks> parse_blocks() {
    std::array<BlockSpec, kNumBlocks> out{};
    uint32_t bi = 0u, gi = 0u, di = 0u, mi = 0u;
    for (uint32_t s = 0u; s < kNumSublayers; ++s) {
        const char ch = kPattern[s];
        if (ch == 'M' || ch == '*') {
            BlockSpec b{};
            b.block_idx = bi;
            b.mixer_sub = s;
            b.mixer = (ch == 'M') ? MixerKind::Gdp : MixerKind::Dsa;
            if (b.mixer == MixerKind::Gdp) {
                b.gdp_idx = gi++;
            } else {
                b.dsa_idx = di++;
            }
            out[bi++] = b;
        } else if (ch == '-') {
            out[bi - 1u].ffn = FfnKind::Dense;
            out[bi - 1u].ffn_sub = s;
        } else if (ch == 'E') {
            out[bi - 1u].ffn = FfnKind::Moe;
            out[bi - 1u].ffn_sub = out[bi - 1u].mixer_sub; // Shortcut MoE lives under mixer_sub
            out[bi - 1u].moe_idx = mi++;
        }
    }
    if (bi != kNumBlocks || gi != kNumGdpBlocks || di != kNumDsaBlocks || mi != kNumMoeBlocks) {
        throw std::runtime_error("Invalid NemoChonk block pattern");
    }
    return out;
}

enum class TtqFormat : uint32_t {
    F32 = 0u,
    BF16 = 1u,
    BFP8_STRIP = 3u, // 16-row strips, 128-tile (2048-col) hardware-chunked: K * 17 B/strip
    BFP4_STRIP = 4u, // 16-row strips, 128-tile (2048-col) hardware-chunked: K * 9 B/strip
};

struct alignas(64) TtqHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_tensors;
    uint32_t num_blocks;
    uint32_t dim;
    uint32_t vocab_size;
    uint32_t num_experts;
    uint32_t expert_fmt;
    uint32_t dense_fmt;
    uint32_t lmhead_fmt;
    uint64_t table_offset;
    uint64_t data_offset;
    uint64_t total_bytes;
};
static_assert(sizeof(TtqHeader) == 64u);

struct alignas(64) TtqEntry {
    char name[88];
    uint32_t format;
    uint32_t rows;
    uint32_t cols;
    uint32_t padded_rows;
    uint64_t offset;
    uint64_t size_bytes;
    uint32_t block_idx;
    uint32_t flags;
};
static_assert(sizeof(TtqEntry) == 128u);

inline uint32_t strip_bytes_for_cols(uint32_t cols, TtqFormat fmt) {
    return (fmt == TtqFormat::BFP4_STRIP) ? (cols * 9u) : (cols * 17u);
}

inline float bf16_to_fp32(uint16_t b) {
    return std::bit_cast<float>(uint32_t(b) << 16);
}

// Pack 16 rows x `cols` FP32 values into one 128-tile hardware-chunked BFP8 strip (cols * 17 B).
inline void pack_bfp8_strip_chunked(const float *rows16, uint32_t cols, uint8_t *dst) {
    const uint32_t k_tiles = cols >> 4;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        uint8_t *e_ptr = dst + size_t(first_t) * 272u;
        uint8_t *d_ptr = e_ptr + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint32_t k0 = (first_t + lt) << 4;
            for (uint32_t r = 0u; r < 16u; ++r) {
                uint8_t exp = 0u;
                pack_bfp8_section(rows16 + size_t(r) * cols + k0, &exp, d_ptr + (size_t(lt) * 16u + r) * 16u);
                e_ptr[size_t(lt) * 16u + r] = exp;
            }
        }
    }
}

// Pack 16 rows x `cols` FP32 values into one 128-tile hardware-chunked BFP4 strip (cols * 9 B).
inline void pack_bfp4_strip_chunked(const float *rows16, uint32_t cols, uint8_t *dst) {
    const uint32_t k_tiles = cols >> 4;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        uint8_t *e_ptr = dst + size_t(first_t) * 144u;
        uint8_t *d_ptr = e_ptr + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint32_t k0 = (first_t + lt) << 4;
            for (uint32_t r = 0u; r < 16u; ++r) {
                uint8_t exp = 0u;
                pack_bfp4_section(rows16 + size_t(r) * cols + k0, &exp, d_ptr + (size_t(lt) * 16u + r) * 8u);
                e_ptr[size_t(lt) * 16u + r] = exp;
            }
        }
    }
}

// Fast, 100% mathematically lossless MXFP4 (E2M1 nibbles + UE8M0 block-32 scales) -> 16-row BFP8 strip!
// Bit-for-bit identical to float32 dequant + pack_bfp8_section for all UE8M0 scales in [2..252],
// with exact fallback to pack_bfp8_section outside that range.
inline void pack_mxfp4_to_bfp8_strip_chunked(const uint8_t *packed_rows16, const uint8_t *scales_rows16, uint32_t cols,
                                             uint8_t *dst) {
    static constexpr uint8_t kMag2[8] = {0u, 1u, 2u, 3u, 4u, 6u, 8u, 12u}; // magnitude * 2
    static constexpr int8_t kExpOff[8] = {0, -1, 0, 0, 1, 1, 2, 2};
    static constexpr uint8_t kShift[8] = {0u, 6u, 5u, 5u, 4u, 4u, 3u, 3u};
    static constexpr float kE2m1F[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                         -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

    const uint32_t k_tiles = cols >> 4;
    const uint32_t packed_stride = cols >> 1;
    const uint32_t scale_stride = cols >> 5;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        uint8_t *e_ptr = dst + size_t(first_t) * 272u;
        uint8_t *d_ptr = e_ptr + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint32_t kt = first_t + lt;
            const uint32_t byte_off = kt << 3; // 16 elements = 8 bytes
            const uint32_t blk32 = kt >> 1;    // 32 elements per UE8M0 scale
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint8_t *pb = packed_rows16 + size_t(r) * packed_stride + byte_off;
                const uint8_t e_s = scales_rows16[size_t(r) * scale_stride + blk32];
                uint8_t *out_d = d_ptr + (size_t(lt) * 16u + r) * 16u;

                if (e_s >= 2u && e_s <= 252u) {
                    uint8_t max_code = 0u;
                    uint8_t nibs[16];
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        const uint8_t v = pb[b];
                        const uint8_t lo = v & 0x0Fu;
                        const uint8_t hi = v >> 4;
                        nibs[2u * b] = lo;
                        nibs[2u * b + 1u] = hi;
                        const uint8_t ml = lo & 7u;
                        const uint8_t mh = hi & 7u;
                        if (ml > max_code) {
                            max_code = ml;
                        }
                        if (mh > max_code) {
                            max_code = mh;
                        }
                    }
                    if (max_code == 0u) {
                        e_ptr[size_t(lt) * 16u + r] = 0u;
                        std::memset(out_d, 0, 16u);
                    } else {
                        e_ptr[size_t(lt) * 16u + r] = uint8_t(int(e_s) + int(kExpOff[max_code]));
                        const uint8_t sh = kShift[max_code];
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            const uint8_t code = nibs[i] & 7u;
                            if (code == 0u) {
                                out_d[i] = 0u;
                            } else {
                                const uint8_t sgn = (nibs[i] & 8u) << 4;
                                out_d[i] = uint8_t(sgn | (kMag2[code] << sh));
                            }
                        }
                    }
                } else {
                    float vals[16];
                    const float sc = std::bit_cast<float>(uint32_t(e_s) << 23);
                    for (uint32_t b = 0u; b < 8u; ++b) {
                        const uint8_t v = pb[b];
                        vals[2u * b] = kE2m1F[v & 0x0Fu] * sc;
                        vals[2u * b + 1u] = kE2m1F[v >> 4] * sc;
                    }
                    uint8_t exp = 0u;
                    pack_bfp8_section(vals, &exp, out_d);
                    e_ptr[size_t(lt) * 16u + r] = exp;
                }
            }
        }
    }
}

// Slice contiguous column tiles [col_tile0 .. col_tile0 + out_k_tiles) from a 128-tile-chunked strip
// into a fresh 128-tile-chunked output strip (zero dequantization, pure memcpy).
inline void slice_chunked_strip(const uint8_t *src_strip, uint32_t full_k_tiles, TtqFormat fmt, uint32_t col_tile0,
                                uint32_t out_k_tiles, uint8_t *dst_strip) {
    const uint32_t tile_bytes = (fmt == TtqFormat::BFP4_STRIP) ? 144u : 272u;
    const uint32_t dat_bytes = (fmt == TtqFormat::BFP4_STRIP) ? 128u : 256u;
    for (uint32_t dst_first = 0u; dst_first < out_k_tiles; dst_first += 128u) {
        const uint32_t dst_ct = std::min(128u, out_k_tiles - dst_first);
        uint8_t *dst_chunk = dst_strip + size_t(dst_first) * tile_bytes;
        uint8_t *dst_dat = dst_chunk + size_t(dst_ct) * 16u;
        for (uint32_t lt = 0u; lt < dst_ct; ++lt) {
            const uint32_t kt = col_tile0 + dst_first + lt;
            const uint32_t src_first = (kt >> 7) << 7;
            const uint32_t src_lt = kt & 127u;
            const uint32_t src_ct = std::min(128u, full_k_tiles - src_first);
            const uint8_t *src_chunk = src_strip + size_t(src_first) * tile_bytes;
            std::memcpy(dst_chunk + size_t(lt) * 16u, src_chunk + size_t(src_lt) * 16u, 16u);
            std::memcpy(dst_dat + size_t(lt) * dat_bytes,
                        src_chunk + size_t(src_ct) * 16u + size_t(src_lt) * dat_bytes, dat_bytes);
        }
    }
}

// Unpack one row `row_in_strip` (0..15) of a 128-tile-chunked BFP8 strip to FP32 for verification.
inline void unpack_bfp8_strip_row(const uint8_t *strip, uint32_t cols, uint32_t row_in_strip, float *out) {
    const uint32_t k_tiles = cols >> 4;
    for (uint32_t first_t = 0u; first_t < k_tiles; first_t += 128u) {
        const uint32_t ct = std::min(128u, k_tiles - first_t);
        const uint8_t *chunk = strip + size_t(first_t) * 272u;
        const uint8_t *dat = chunk + size_t(ct) * 16u;
        for (uint32_t lt = 0u; lt < ct; ++lt) {
            const uint8_t exp = chunk[size_t(lt) * 16u + row_in_strip];
            const uint8_t *dp = dat + (size_t(lt) * 16u + row_in_strip) * 16u;
            float *dst = out + size_t(first_t + lt) * 16u;
            if (exp == 0u) {
                std::memset(dst, 0, 16u * sizeof(float));
                continue;
            }
            const float scale = std::bit_cast<float>(uint32_t(exp > 6u ? exp - 6u : 0u) << 23);
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint8_t b = dp[i];
                const float mag = float(b & 0x7Fu) * scale;
                dst[i] = (b & 0x80u) ? -mag : mag;
            }
        }
    }
}

// Zero-copy host reader for NCTQ v1 files (mmap tok_embeddings + streaming pread + POSIX_FADV_DONTNEED).
class TtqReader {
  public:
    explicit TtqReader(const std::string &path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open TTQ file: " + path);
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || size_t(st.st_size) < sizeof(TtqHeader)) {
            ::close(fd_);
            throw std::runtime_error("Invalid TTQ file size: " + path);
        }
        file_size_ = size_t(st.st_size);
        pread_exact(0u, &header_, sizeof(header_));
        if (header_.magic != kTtqMagic || header_.version != kTtqVersion) {
            ::close(fd_);
            throw std::runtime_error("Invalid TTQ magic/version in " + path);
        }
        entries_.resize(header_.num_tensors);
        pread_exact(header_.table_offset, entries_.data(), entries_.size() * sizeof(TtqEntry));
        index_.reserve(entries_.size() * 2u);
        for (size_t i = 0; i < entries_.size(); ++i) {
            index_.emplace(std::string_view(entries_[i].name), i);
        }
    }

    ~TtqReader() {
        if (emb_map_ != nullptr && emb_map_ != MAP_FAILED) {
            ::munmap(emb_map_, emb_map_bytes_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }

    TtqReader(const TtqReader &) = delete;
    TtqReader &operator=(const TtqReader &) = delete;

    const TtqHeader &header() const {
        return header_;
    }

    const std::vector<TtqEntry> &entries() const {
        return entries_;
    }

    const TtqEntry &find(std::string_view name) const {
        const auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("Missing tensor in TTQ: " + std::string(name));
        }
        return entries_[it->second];
    }

    bool has(std::string_view name) const {
        return index_.find(name) != index_.end();
    }

    void read_tensor(const TtqEntry &e, void *dst, bool advise_dontneed = true) const {
        pread_exact(e.offset, dst, e.size_bytes);
        if (advise_dontneed && e.size_bytes >= (1u << 20)) {
            ::posix_fadvise(fd_, off_t(e.offset), off_t(e.size_bytes), POSIX_FADV_DONTNEED);
        }
    }

    void read_slice(const TtqEntry &e, uint64_t rel_off, void *dst, size_t nbytes, bool advise_dontneed = true) const {
        if (rel_off + nbytes > e.size_bytes) {
            throw std::runtime_error("TTQ slice out of bounds for " + std::string(e.name));
        }
        pread_exact(e.offset + rel_off, dst, nbytes);
        if (advise_dontneed && nbytes >= (1u << 20)) {
            ::posix_fadvise(fd_, off_t(e.offset + rel_off), off_t(nbytes), POSIX_FADV_DONTNEED);
        }
    }

    std::vector<float> read_f32(std::string_view name) const {
        const TtqEntry &e = find(name);
        if (e.format != uint32_t(TtqFormat::F32)) {
            throw std::runtime_error("Expected F32 tensor: " + std::string(name));
        }
        std::vector<float> v(e.size_bytes / sizeof(float));
        read_tensor(e, v.data(), false);
        return v;
    }

    std::vector<uint16_t> read_bf16(std::string_view name) const {
        const TtqEntry &e = find(name);
        if (e.format != uint32_t(TtqFormat::BF16)) {
            throw std::runtime_error("Expected BF16 tensor: " + std::string(name));
        }
        std::vector<uint16_t> v(e.size_bytes / sizeof(uint16_t));
        read_tensor(e, v.data(), false);
        return v;
    }

    // Host-RAM mmap of tok_embeddings.weight (BF16 [262144, 3072] = 0 bytes GDDR6!).
    const uint16_t *mmap_tok_embeddings() {
        if (emb_ptr_ != nullptr) {
            return emb_ptr_;
        }
        const TtqEntry &e = find("tok_embeddings.weight");
        if (e.format != uint32_t(TtqFormat::BF16) || e.rows != kVocabSize || e.cols != kDim) {
            throw std::runtime_error("Unexpected tok_embeddings.weight descriptor");
        }
        const uint64_t pg = uint64_t(::sysconf(_SC_PAGESIZE));
        const uint64_t map_off = (e.offset / pg) * pg;
        const uint64_t delta = e.offset - map_off;
        emb_map_bytes_ = size_t(e.size_bytes + delta);
        emb_map_ = ::mmap(nullptr, emb_map_bytes_, PROT_READ, MAP_PRIVATE, fd_, off_t(map_off));
        if (emb_map_ == MAP_FAILED) {
            emb_map_ = nullptr;
            throw std::runtime_error("Failed to mmap tok_embeddings.weight from TTQ");
        }
        emb_ptr_ = (const uint16_t *)((const uint8_t *)emb_map_ + delta);
        return emb_ptr_;
    }

  private:
    void pread_exact(uint64_t off, void *dst, size_t nbytes) const {
        uint8_t *p = (uint8_t *)dst;
        size_t done = 0u;
        while (done < nbytes) {
            const ssize_t got = ::pread(fd_, p + done, nbytes - done, off_t(off + done));
            if (got <= 0) {
                throw std::runtime_error("Short pread on TTQ file " + path_);
            }
            done += size_t(got);
        }
    }

    std::string path_;
    int fd_ = -1;
    size_t file_size_ = 0u;
    TtqHeader header_{};
    std::vector<TtqEntry> entries_;
    std::unordered_map<std::string_view, size_t> index_;
    void *emb_map_ = nullptr;
    size_t emb_map_bytes_ = 0u;
    const uint16_t *emb_ptr_ = nullptr;
};

} // namespace nc
