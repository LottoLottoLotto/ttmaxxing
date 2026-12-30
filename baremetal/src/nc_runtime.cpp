// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// 4-chip QuietBox 2 host runtime, audited GDDR6 arena allocator, parallel BAR4 WC weight uploader,
// resident ERISC1 + nc_tramp overlay manager, and PyTorch golden / Stage 2 verification harness
// for NemoChonk-Nano-95B-A7B-Preview.
#include "nc_runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <unistd.h>
#include <unordered_map>

#include "nc_pf_mixer_trisc.h"
#include "nc_pf_trisc.h"
#include "nc_tramp.h"
#include "qb2_eth.h"
#include "../third_party/yyjson/yyjson.h"

namespace nc {

namespace {

static constexpr uint8_t kNcTrampBin[] = {
#include "nc_tramp.inc"
};
static constexpr uint8_t kBriscNcDecBin[] = {
#include "brisc_nc_dec.inc"
};
static constexpr uint8_t kWorkerNcDecNcriscBin[] = {
#include "worker_nc_dec_ncrisc.inc"
};
static constexpr uint8_t kWorkerNcDecTrisc0Bin[] = {
#include "worker_nc_dec_trisc0.inc"
};
static constexpr uint8_t kWorkerNcDecTrisc1Bin[] = {
#include "worker_nc_dec_trisc1.inc"
};
static constexpr uint8_t kWorkerNcDecTrisc2Bin[] = {
#include "worker_nc_dec_trisc2.inc"
};
static constexpr uint8_t kBriscNcDecB1Bin[] = {
#include "brisc_nc_dec_b1.inc"
};
static constexpr uint8_t kWorkerNcDecB1NcriscBin[] = {
#include "worker_nc_dec_b1_ncrisc.inc"
};
static constexpr uint8_t kWorkerNcDecB1Trisc0Bin[] = {
#include "worker_nc_dec_b1_trisc0.inc"
};
static constexpr uint8_t kWorkerNcDecB1Trisc1Bin[] = {
#include "worker_nc_dec_b1_trisc1.inc"
};
static constexpr uint8_t kWorkerNcDecB1Trisc2Bin[] = {
#include "worker_nc_dec_b1_trisc2.inc"
};
static constexpr uint8_t kBriscNcPfBin[] = {
#include "brisc_nc_pf.inc"
};
static constexpr uint8_t kNcriscNcPfBin[] = {
#include "ncrisc_nc_pf.inc"
};
static constexpr uint8_t kTriscNcPf0Bin[] = {
#include "trisc_nc_pf_0.inc"
};
static constexpr uint8_t kTriscNcPf1Bin[] = {
#include "trisc_nc_pf_1.inc"
};
static constexpr uint8_t kTriscNcPf2Bin[] = {
#include "trisc_nc_pf_2.inc"
};

static inline uint32_t pad64(size_t n) {
    return uint32_t((n + 63u) & ~size_t(63u));
}

static inline uint64_t pad64_u64(uint64_t n) {
    return (n + 63ull) & ~63ull;
}

static inline uint32_t ttq_fmt_to_wfmt(uint32_t ttq_fmt) {
    return (ttq_fmt == uint32_t(TtqFormat::BFP4_STRIP)) ? NC_WFMT_BFP4 : NC_WFMT_BFP8;
}

// Write a contiguous 8-channel striped sequence of 16-row strips (row-sliced [row_strip0 .. row_strip0 + n_strips))
// directly from TTQ onto chip `r` starting at `dram_base` (rotation `rot`).
static void upload_row_sliced_strips(TtQb2Session &sess, size_t r, const TtqReader &rd, const TtqEntry &e,
                                     uint32_t row_strip0, uint32_t n_strips, uint32_t dram_base, uint32_t rot,
                                     uint32_t dst_strip0 = 0u) {
    const auto fmt = TtqFormat(e.format);
    const uint32_t sb = strip_bytes_for_cols(e.cols, fmt);
    const uint32_t total_dst_strips = dst_strip0 + n_strips;
    const uint32_t slots_per_ch = (total_dst_strips + 7u) >> 3;

    // Stream in chunks of up to 256 strips (~13 MiB) to keep host RAM tiny while maximizing BAR4 WC bursts!
    constexpr uint32_t kChunkStrips = 256u;
    std::vector<uint8_t> raw(size_t(std::min(n_strips, kChunkStrips)) * sb);
    std::array<std::vector<uint8_t>, 8> ch_buf;
    std::array<uint32_t, 8> ch_first_slot{};

    for (uint32_t off = 0u; off < n_strips; off += kChunkStrips) {
        const uint32_t cnt = std::min(kChunkStrips, n_strips - off);
        rd.read_slice(e, uint64_t(row_strip0 + off) * sb, raw.data(), size_t(cnt) * sb, false);

        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            ch_buf[ch].clear();
            ch_first_slot[ch] = 0xFFFFFFFFu;
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t gs = dst_strip0 + off + i;
            const uint32_t ch = (gs + rot) & 7u;
            const uint32_t slot = gs >> 3;
            if (ch_first_slot[ch] == 0xFFFFFFFFu) {
                ch_first_slot[ch] = slot;
            }
            const size_t pos = ch_buf[ch].size();
            ch_buf[ch].resize(pos + sb);
            std::memcpy(ch_buf[ch].data() + pos, raw.data() + size_t(i) * sb, sb);
        }
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (!ch_buf[ch].empty()) {
                sess.write_dram(r, ch, uint64_t(dram_base) + uint64_t(ch_first_slot[ch]) * sb, ch_buf[ch].data(),
                                ch_buf[ch].size());
            }
        }
    }
    (void)slots_per_ch;
}

// Column-slice a full [rows, full_cols] TTQ strip matrix to [rows, out_cols] starting at column tile `col_tile0`,
// and upload 8-channel striped onto chip `r` starting at `dram_base` (rotation `rot`).
static void upload_col_sliced_strips(TtQb2Session &sess, size_t r, const TtqReader &rd, const TtqEntry &e,
                                     uint32_t col_tile0, uint32_t out_k_tiles, uint32_t dram_base, uint32_t rot) {
    const auto fmt = TtqFormat(e.format);
    const uint32_t full_k_tiles = e.cols >> 4;
    const uint32_t n_strips = e.padded_rows >> 4;
    const uint32_t src_sb = strip_bytes_for_cols(e.cols, fmt);
    const uint32_t dst_sb = strip_bytes_for_cols(out_k_tiles << 4, fmt);

    std::vector<uint8_t> raw(size_t(n_strips) * src_sb);
    rd.read_tensor(e, raw.data(), false);

    std::array<std::vector<uint8_t>, 8> ch_buf;
    const uint32_t max_slots = (n_strips + 7u) >> 3;
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        ch_buf[ch].reserve(size_t(max_slots) * dst_sb);
    }

    std::vector<uint8_t> tmp(dst_sb);
    for (uint32_t s = 0u; s < n_strips; ++s) {
        slice_chunked_strip(raw.data() + size_t(s) * src_sb, full_k_tiles, fmt, col_tile0, out_k_tiles, tmp.data());
        const uint32_t ch = (s + rot) & 7u;
        const size_t pos = ch_buf[ch].size();
        ch_buf[ch].resize(pos + dst_sb);
        std::memcpy(ch_buf[ch].data() + pos, tmp.data(), dst_sb);
    }
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) {
            sess.write_dram(r, ch, dram_base, ch_buf[ch].data(), ch_buf[ch].size());
        }
    }
}

// Per-layer prefill-only flags stored in unused NcLayerDesc::pad (MUST match src/nc_pf_noc.h!)
constexpr uint32_t kPfFlagSpLatent = 1u << 0;
constexpr uint32_t kPfFlagSpFfn = 1u << 1;

// Shared step_faces policy (MUST match pf_gemm64_step_faces in src/nc_pf_noc.h; 0 B extra GDDR6!).
static inline uint32_t pf_gemm64_step_faces_host(uint32_t k_blocks) {
    if (k_blocks == 6u || k_blocks == 12u) {
        return 24u;
    }
    if ((k_blocks & 3u) == 0u) {
        return 16u;
    }
    if (k_blocks == 3u) {
        return 12u;
    }
    if ((k_blocks & 1u) == 0u) {
        return 8u;
    }
    return 4u;
}

// 100% lossless bit-exact repacking of 16-row TTQ BFP8/BFP4 strips into 64x64 2D-mcast blocks!
// Uses dynamic step_faces = pf_gemm64_step_faces_host(k_blocks) (16/12/8/4, 0 B extra GDDR6!).
// Because pack_bfp8/bfp4_strip_chunked and trisc_mm 64x64 blocks share bit-identical 16-element along-K sections,
// repacking is pure memcpy of 16 B exponent + 256/128 B data per (f, fc) — zero dequant/requant!
static void upload_pf_64x64_row_sliced(TtQb2Session &sess, size_t r, const TtqReader &rd, const TtqEntry &e,
                                       uint32_t row_strip0, uint32_t n_strips, uint32_t dram_base,
                                       uint32_t dst_nb0 = 0u) {
    if ((n_strips & 3u) != 0u || (e.cols & 63u) != 0u) {
        throw std::runtime_error("upload_pf_64x64_row_sliced: dims must be multiples of 64");
    }
    const auto fmt = TtqFormat(e.format);
    const bool is_bfp4 = (fmt == TtqFormat::BFP4_STRIP);
    const uint32_t tile_b = is_bfp4 ? 144u : 272u;
    const uint32_t dat_tile_b = is_bfp4 ? 128u : 256u;
    const uint32_t k_blocks = e.cols >> 6;
    const uint32_t sf = pf_gemm64_step_faces_host(k_blocks);
    const uint32_t w_blk_b = sf * (is_bfp4 ? 576u : 1088u);
    const uint32_t exp_blk_b = sf * 64u;
    const uint32_t k_tiles = e.cols >> 4;
    const uint32_t k_steps = k_tiles / sf;
    const uint32_t sb = strip_bytes_for_cols(e.cols, fmt);
    const uint32_t n_blocks = n_strips >> 2;

    std::vector<uint8_t> raw(size_t(n_strips) * sb);
    rd.read_slice(e, uint64_t(row_strip0) * sb, raw.data(), raw.size(), false);

    std::array<std::vector<uint8_t>, 8> ch_buf;
    std::array<uint32_t, 8> ch_first_slot{};
    ch_first_slot.fill(0xFFFFFFFFu);

    const uint32_t row_blk_bytes = k_steps * w_blk_b;
    std::vector<uint8_t> blk_row(row_blk_bytes);

    for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
        const uint32_t dst_nb = dst_nb0 + nb;
        const uint32_t ch = dst_nb & 7u;
        const uint32_t ch_b = dst_nb >> 3;
        if (ch_first_slot[ch] == 0xFFFFFFFFu) {
            ch_first_slot[ch] = ch_b;
        }
        const uint8_t *sp[4] = {
            raw.data() + size_t(nb * 4u + 0u) * sb,
            raw.data() + size_t(nb * 4u + 1u) * sb,
            raw.data() + size_t(nb * 4u + 2u) * sb,
            raw.data() + size_t(nb * 4u + 3u) * sb,
        };
        for (uint32_t ks = 0u; ks < k_steps; ++ks) {
            uint8_t *blk = blk_row.data() + size_t(ks) * w_blk_b;
            uint8_t *exp_dst = blk;
            uint8_t *dat_dst = blk + exp_blk_b;
            for (uint32_t f = 0u; f < sf; ++f) {
                const uint32_t kt = ks * sf + f;
                const uint32_t chunk = kt >> 7;
                const uint32_t lt = kt & 127u;
                const uint32_t ct = std::min(128u, k_tiles - (chunk << 7));
                const size_t chunk_off = size_t(chunk << 7) * tile_b;
                const size_t e_off = chunk_off + size_t(lt) * 16u;
                const size_t d_off = chunk_off + size_t(ct) * 16u + size_t(lt) * dat_tile_b;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const uint32_t z = f * 4u + fc;
                    std::memcpy(exp_dst + size_t(z) * 16u, sp[fc] + e_off, 16u);
                    std::memcpy(dat_dst + size_t(z) * dat_tile_b, sp[fc] + d_off, dat_tile_b);
                }
            }
        }
        const size_t pos = ch_buf[ch].size();
        ch_buf[ch].resize(pos + row_blk_bytes);
        std::memcpy(ch_buf[ch].data() + pos, blk_row.data(), row_blk_bytes);
    }

    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) {
            sess.write_dram(r, ch, uint64_t(dram_base) + uint64_t(ch_first_slot[ch]) * row_blk_bytes,
                            ch_buf[ch].data(), ch_buf[ch].size());
        }
    }
}

static void upload_pf_64x64_col_sliced(TtQb2Session &sess, size_t r, const TtqReader &rd, const TtqEntry &e,
                                       uint32_t col_tile0, uint32_t out_k_tiles, uint32_t dram_base) {
    if ((e.padded_rows & 63u) != 0u || (out_k_tiles & 3u) != 0u) {
        throw std::runtime_error("upload_pf_64x64_col_sliced: dims must be multiples of 64");
    }
    const auto fmt = TtqFormat(e.format);
    const bool is_bfp4 = (fmt == TtqFormat::BFP4_STRIP);
    const uint32_t tile_b = is_bfp4 ? 144u : 272u;
    const uint32_t dat_tile_b = is_bfp4 ? 128u : 256u;
    const uint32_t k_blocks = out_k_tiles >> 2;
    const uint32_t sf = pf_gemm64_step_faces_host(k_blocks);
    const uint32_t w_blk_b = sf * (is_bfp4 ? 576u : 1088u);
    const uint32_t exp_blk_b = sf * 64u;
    const uint32_t full_k_tiles = e.cols >> 4;
    const uint32_t k_steps = out_k_tiles / sf;
    const uint32_t n_strips = e.padded_rows >> 4;
    const uint32_t n_blocks = n_strips >> 2;
    const uint32_t src_sb = strip_bytes_for_cols(e.cols, fmt);

    std::vector<uint8_t> raw(size_t(n_strips) * src_sb);
    rd.read_tensor(e, raw.data(), false);

    std::array<std::vector<uint8_t>, 8> ch_buf;
    const uint32_t row_blk_bytes = k_steps * w_blk_b;
    std::vector<uint8_t> blk_row(row_blk_bytes);

    for (uint32_t nb = 0u; nb < n_blocks; ++nb) {
        const uint32_t ch = nb & 7u;
        const uint8_t *sp[4] = {
            raw.data() + size_t(nb * 4u + 0u) * src_sb,
            raw.data() + size_t(nb * 4u + 1u) * src_sb,
            raw.data() + size_t(nb * 4u + 2u) * src_sb,
            raw.data() + size_t(nb * 4u + 3u) * src_sb,
        };
        for (uint32_t ks = 0u; ks < k_steps; ++ks) {
            uint8_t *blk = blk_row.data() + size_t(ks) * w_blk_b;
            uint8_t *exp_dst = blk;
            uint8_t *dat_dst = blk + exp_blk_b;
            for (uint32_t f = 0u; f < sf; ++f) {
                const uint32_t kt = col_tile0 + ks * sf + f;
                const uint32_t chunk = kt >> 7;
                const uint32_t lt = kt & 127u;
                const uint32_t ct = std::min(128u, full_k_tiles - (chunk << 7));
                const size_t chunk_off = size_t(chunk << 7) * tile_b;
                const size_t e_off = chunk_off + size_t(lt) * 16u;
                const size_t d_off = chunk_off + size_t(ct) * 16u + size_t(lt) * dat_tile_b;
                for (uint32_t fc = 0u; fc < 4u; ++fc) {
                    const uint32_t z = f * 4u + fc;
                    std::memcpy(exp_dst + size_t(z) * 16u, sp[fc] + e_off, 16u);
                    std::memcpy(dat_dst + size_t(z) * dat_tile_b, sp[fc] + d_off, dat_tile_b);
                }
            }
        }
        const size_t pos = ch_buf[ch].size();
        ch_buf[ch].resize(pos + row_blk_bytes);
        std::memcpy(ch_buf[ch].data() + pos, blk_row.data(), row_blk_bytes);
    }

    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (!ch_buf[ch].empty()) {
            sess.write_dram(r, ch, dram_base, ch_buf[ch].data(), ch_buf[ch].size());
        }
    }
}

static void unpack_dsa_blk_f32(const uint8_t *blk, std::vector<float> &out) {
    // 16 tokens x (256 K + 256 V + 128 K_idx) = 10,240 floats
    out.resize(16u * (256u + 256u + 128u));
    auto unpack_mat = [&](const uint8_t *src, uint32_t dim, float *dst) {
        const uint32_t faces = dim >> 4;
        const uint8_t *e_ptr = src;
        const uint8_t *d_ptr = src + faces * 16u;
        for (uint32_t f = 0u; f < faces; ++f) {
            for (uint32_t t = 0u; t < 16u; ++t) {
                const uint8_t e = e_ptr[f * 16u + t];
                const uint8_t *dp = d_ptr + (f * 16u + t) * 16u;
                float *dr = dst + t * dim + (f << 4);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t b = dp[i];
                    const uint32_t sign = uint32_t(b >> 7);
                    const uint32_t mag = uint32_t(b & 0x7Fu);
                    if (e == 0u || mag == 0u) {
                        dr[i] = 0.0f;
                    } else {
                        const uint32_t lz = uint32_t(__builtin_clz(mag)) - 25u;
                        const int32_t exp_u = int32_t(e) - int32_t(lz);
                        if (exp_u <= 0) {
                            dr[i] = 0.0f;
                        } else {
                            const uint32_t mant = ((mag << (lz + 1u)) & 0x7Fu) << 16;
                            const uint32_t bits = (sign << 31) | (uint32_t(exp_u) << 23) | mant;
                            float fv = 0.0f;
                            std::memcpy(&fv, &bits, sizeof(float));
                            dr[i] = fv;
                        }
                    }
                }
            }
        }
    };
    unpack_mat(blk + 0u, 256u, out.data());
    unpack_mat(blk + 4352u, 256u, out.data() + 4096u);
    unpack_mat(blk + 8704u, 128u, out.data() + 8192u);
}

// ============================================================================
// Self-contained zero-dependency .npz (ZIP_STORED + NPY v1/v2) reader
// ============================================================================
struct NpyArray {
    std::string dtype;
    std::vector<size_t> shape;
    std::vector<uint8_t> data;

    size_t numel() const {
        size_t n = 1u;
        for (size_t s : shape) {
            n *= s;
        }
        return n;
    }
    const float *as_f32() const {
        if (dtype.find("f4") == std::string::npos) {
            throw std::runtime_error("NPY array is not float32: " + dtype);
        }
        return reinterpret_cast<const float *>(data.data());
    }
    const int64_t *as_i64() const {
        if (dtype.find("i8") == std::string::npos) {
            throw std::runtime_error("NPY array is not int64: " + dtype);
        }
        return reinterpret_cast<const int64_t *>(data.data());
    }
    const int32_t *as_i32() const {
        if (dtype.find("i4") == std::string::npos) {
            throw std::runtime_error("NPY array is not int32: " + dtype);
        }
        return reinterpret_cast<const int32_t *>(data.data());
    }
};

static NpyArray parse_npy_bytes(const uint8_t *buf, size_t len) {
    if (len < 10u || std::memcmp(buf, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("Invalid NPY magic");
    }
    const uint8_t maj = buf[6];
    size_t hdr_len = 0u;
    size_t hdr_off = 0u;
    if (maj == 1u) {
        hdr_len = uint16_t(buf[8]) | (uint16_t(buf[9]) << 8);
        hdr_off = 10u;
    } else if (maj == 2u || maj == 3u) {
        hdr_len = uint32_t(buf[8]) | (uint32_t(buf[9]) << 8) | (uint32_t(buf[10]) << 16) | (uint32_t(buf[11]) << 24);
        hdr_off = 12u;
    } else {
        throw std::runtime_error("Unsupported NPY version");
    }
    const std::string hdr(reinterpret_cast<const char *>(buf + hdr_off), hdr_len);
    NpyArray out;
    {
        const size_t p = hdr.find("'descr'");
        const size_t q1 = hdr.find('\'', p + 7u);
        const size_t q2 = hdr.find('\'', q1 + 1u);
        out.dtype = hdr.substr(q1 + 1u, q2 - q1 - 1u);
    }
    {
        const size_t p = hdr.find("'shape'");
        const size_t lp = hdr.find('(', p);
        const size_t rp = hdr.find(')', lp);
        const std::string sh = hdr.substr(lp + 1u, rp - lp - 1u);
        size_t pos = 0u;
        while (pos < sh.size()) {
            while (pos < sh.size() && (sh[pos] == ' ' || sh[pos] == ',')) {
                ++pos;
            }
            if (pos >= sh.size()) {
                break;
            }
            size_t end = pos;
            while (end < sh.size() && sh[end] >= '0' && sh[end] <= '9') {
                ++end;
            }
            if (end > pos) {
                out.shape.push_back(std::stoull(sh.substr(pos, end - pos)));
            }
            pos = end;
        }
    }
    const size_t dat_off = hdr_off + hdr_len;
    out.data.assign(buf + dat_off, buf + len);
    return out;
}

static std::unordered_map<std::string, NpyArray> load_npz(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("Failed to open golden NPZ: " + path);
    }
    const size_t fsz = size_t(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> bytes(fsz);
    f.read(reinterpret_cast<char *>(bytes.data()), std::streamsize(fsz));

    auto rd16 = [&](size_t o) -> uint16_t { return uint16_t(bytes[o]) | (uint16_t(bytes[o + 1]) << 8); };
    auto rd32 = [&](size_t o) -> uint32_t {
        return uint32_t(bytes[o]) | (uint32_t(bytes[o + 1]) << 8) | (uint32_t(bytes[o + 2]) << 16) |
               (uint32_t(bytes[o + 3]) << 24);
    };

    // Locate End-Of-Central-Directory (EOCD) record
    size_t eocd = fsz - 22u;
    while (eocd > 0u && rd32(eocd) != 0x06054B50u) {
        --eocd;
    }
    if (rd32(eocd) != 0x06054B50u) {
        throw std::runtime_error("Invalid ZIP/NPZ EOCD in " + path);
    }
    const uint16_t num_entries = rd16(eocd + 10u);
    const uint32_t cd_off = rd32(eocd + 16u);

    std::unordered_map<std::string, NpyArray> out;
    size_t off = cd_off;
    for (uint16_t i = 0u; i < num_entries; ++i) {
        if (rd32(off) != 0x02014B50u) {
            throw std::runtime_error("Corrupt ZIP central directory in " + path);
        }
        const uint16_t method = rd16(off + 10u);
        const uint32_t comp_sz = rd32(off + 20u);
        const uint16_t name_len = rd16(off + 28u);
        const uint16_t extra_len = rd16(off + 30u);
        const uint16_t comm_len = rd16(off + 32u);
        const uint32_t loc_off = rd32(off + 42u);
        std::string name(reinterpret_cast<const char *>(bytes.data() + off + 46u), name_len);
        off += 46u + name_len + extra_len + comm_len;

        if (method != 0u) {
            throw std::runtime_error("Compressed NPZ entry not supported (use np.savez, not savez_compressed): " +
                                     name);
        }
        const uint16_t loc_name_len = rd16(loc_off + 26u);
        const uint16_t loc_extra_len = rd16(loc_off + 28u);
        const size_t data_off = size_t(loc_off) + 30u + loc_name_len + loc_extra_len;
        if (name.size() > 4u && name.substr(name.size() - 4u) == ".npy") {
            name.resize(name.size() - 4u);
        }
        out.emplace(std::move(name), parse_npy_bytes(bytes.data() + data_off, comp_sz));
    }
    return out;
}

struct VecMetrics {
    double cos_sim = 0.0;
    double rel_rms = 0.0;
    double max_abs = 0.0;
};

static VecMetrics compare_f32(const float *ref, const float *got, size_t n) {
    double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0, mabs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = double(ref[i]);
        const double g = double(got[i]);
        const double d = g - r;
        dot += r * g;
        nr += r * r;
        ng += g * g;
        diff2 += d * d;
        mabs = std::max(mabs, std::abs(d));
    }
    VecMetrics m{};
    m.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
    m.rel_rms = (nr > 0.0) ? std::sqrt(diff2 / nr) : std::sqrt(diff2);
    m.max_abs = mabs;
    return m;
}

struct LogitMetrics {
    VecMetrics vec{};
    double kl_ref_dev = 0.0;
    uint32_t top1_ref = 0u;
    uint32_t top1_dev = 0u;
    double ref_margin = 0.0;
    double dev_margin = 0.0;
    uint32_t top5_overlap = 0u;
};

static LogitMetrics compare_logits(const float *ref, const float *dev, size_t V) {
    LogitMetrics out{};
    out.vec = compare_f32(ref, dev, V);

    double mr = -1e30, md = -1e30;
    for (size_t i = 0; i < V; ++i) {
        mr = std::max(mr, double(ref[i]));
        md = std::max(md, double(dev[i]));
    }
    double sum_r = 0.0, sum_d = 0.0;
    for (size_t i = 0; i < V; ++i) {
        sum_r += std::exp(double(ref[i]) - mr);
        sum_d += std::exp(double(dev[i]) - md);
    }
    const double lzr = mr + std::log(sum_r);
    const double lzd = md + std::log(sum_d);
    double kl = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const double lpr = double(ref[i]) - lzr;
        const double lpd = double(dev[i]) - lzd;
        const double pr = std::exp(lpr);
        if (pr > 1e-30) {
            kl += pr * (lpr - lpd);
        }
    }
    out.kl_ref_dev = kl;

    auto topk = [&](const float *x) {
        std::array<std::pair<float, uint32_t>, 5> top{};
        for (auto &p : top) {
            p = {-1e30f, 0u};
        }
        for (uint32_t i = 0; i < V; ++i) {
            if (x[i] > top[4].first) {
                top[4] = {x[i], i};
                for (int j = 4; j > 0 && top[j].first > top[j - 1].first; --j) {
                    std::swap(top[j], top[j - 1]);
                }
            }
        }
        return top;
    };
    const auto tr = topk(ref);
    const auto td = topk(dev);
    out.top1_ref = tr[0].second;
    out.top1_dev = td[0].second;
    out.ref_margin = double(tr[0].first - tr[1].first);
    out.dev_margin = double(td[0].first - td[1].first);
    uint32_t ov = 0u;
    for (auto &a : tr) {
        for (auto &b : td) {
            if (a.second == b.second) {
                ++ov;
                break;
            }
        }
    }
    out.top5_overlap = ov;
    return out;
}

} // namespace

// ============================================================================
// NcRuntime implementation
// ============================================================================

NcRuntime::~NcRuntime() {
    shutdown();
}

void NcRuntime::shutdown() {
    if (!booted_) {
        sess_.close();
        return;
    }
    if (!faulted_) {
        try {
            if (active_ovl_ == NcActiveOverlay::Decode || active_ovl_ == NcActiveOverlay::DecodeB1) {
                const uint32_t seq = ++dec_cmd_seq_;
                NcDecCmd cmd{};
                cmd.go = seq;
                cmd.op = NC_OP_STOP;
                for (size_t r = 0; r < sess_.num_chips(); ++r) {
                    const uint32_t root = sess_.grid(r).coords[0];
                    sess_.write_l1(r, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                                   sizeof(cmd) - 4u);
                    sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
                }
                poll_decode_done(seq, 2000u);
            }
        } catch (...) {
        }
    }
    try {
        sess_.stop_erisc1();
    } catch (...) {
    }
    try {
        sess_.hold_all_brisc();
    } catch (...) {
    }
    if (sess_.is_silicon()) {
        try {
            sess_.apply_dvfs(1350u, false);
        } catch (...) {
        }
    }
    sess_.close();
    booted_ = false;
    active_ovl_ = NcActiveOverlay::None;
}

void NcRuntime::print_memory_ledger() const {
    const auto &L = ledger_;
    const double g = 1024.0 * 1024.0 * 1024.0;
    const double m = 1024.0 * 1024.0;
    const double cap_tot = double(L.ch_cap_bytes) * 8.0;
    std::printf("\n=== NemoChonk-Nano-95B Audited Per-Chip GDDR6 Ledger (Safe Cap: %.2f GiB / 32.00 GiB) ===\n",
                cap_tot / g);
    std::printf("  Host-RAM mmap tok_embeddings (BF16)       : %7.3f GiB (0.000 GiB GDDR6)\n",
                (double(kVocabSize) * double(kDim) * 2.0) / g);
    std::printf("  Routed Experts (single-copy 16-row strips): %7.3f GiB\n", double(L.routed_experts_bytes) / g);
    std::printf("  Non-Expert Dense Weights (decode strips)  : %7.3f GiB\n", double(L.dense_decode_bytes) / g);
    std::printf("  Non-Expert Dense Weights (prefill 64x64)  : %7.3f GiB\n", double(L.dense_prefill_bytes) / g);
    std::printf("  LM Head (65,536 rows/chip)                : %7.3f GiB\n", double(L.lm_head_bytes) / g);
    if (L.draft_lmhead_bytes > 0u) {
        std::printf("  Draft LM Head (BFP4 along-K, 65K/chip)    : %7.3f GiB\n", double(L.draft_lmhead_bytes) / g);
    }
    std::printf("  Metadata (norms/biases/conv/decay/idx)    : %7.2f MiB\n", double(L.metadata_bytes) / m);
    std::printf("  GDP Live States (32L x 40 slots FP32+conv): %7.2f MiB\n", double(L.gdp_live_bytes) / m);
    std::printf("  GDP Snapshot Reserve (64 slots)           : %7.2f MiB\n", double(L.gdp_snap_reserve_bytes) / m);
    std::printf("  DSA Paged BFP8 KV+Idx Pool (%uL, %u pgs) : %7.3f GiB  (%u max KV tokens = %.1fK)\n",
                L.dsa_kv_layers_reserved, L.max_kv_pages, double(L.dsa_kv_pool_bytes) / g, L.max_kv_tokens,
                double(L.max_kv_tokens) / 1024.0);
    std::printf("  Stage 3 MTP Drafter (%s)             : %7.3f GiB\n", mtp_loaded_ ? "LOADED " : "reserve",
                double(L.mtp_reserve_bytes) / g);
    // --- S6_VISION ---
    std::printf("  Stage 6 Vision Encoder (%s)          : %7.3f GiB\n",
                vis_loaded_ ? (vis_cfg_.sp_mode ? "SP=4   " : "TP=4   ") : "reserve",
                double(L.vision_reserve_bytes) / g);
    // --- /S6_VISION ---
    std::printf("  Runtime Scratch / Overlays / Logits/Snaps : %7.2f MiB\n", double(L.runtime_scratch_bytes) / m);
    std::printf("  -------------------------------------------------------------------------\n");
    std::printf("  TOTAL ALLOCATED + RESERVED / CHIP         : %7.3f GiB / %.2f GiB  (free: %.3f GiB)\n",
                double(L.total_per_chip_bytes) / g, cap_tot / g, (cap_tot - double(L.total_per_chip_bytes)) / g);
    auto fmt_tag = [](uint32_t wf) -> const char * { return (wf == NC_WFMT_BFP4) ? "BFP4" : "BFP8"; };
    auto sum_bit = [&](uint32_t bit, bool is_exp, auto pred) -> const char * {
        uint32_t n4 = 0u, n8 = 0u;
        for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
            if (!pred(bi)) {
                continue;
            }
            const bool is4 = ((layers_[bi].wfmt_mask & NC_WFMT_MASK_VALID) != 0u)
                                 ? ((layers_[bi].wfmt_mask & bit) != 0u)
                                 : ((is_exp ? layers_[bi].wfmt_expert : layers_[bi].wfmt_dense) == NC_WFMT_BFP4);
            if (is4) {
                ++n4;
            } else {
                ++n8;
            }
        }
        return (n4 > 0u && n8 > 0u) ? "MIXED" : ((n4 > 0u) ? "BFP4" : "BFP8");
    };
    std::printf("  LIVE WEIGHT PRECISION                     : exp=(w1:%s,w2:%s) gdp=(qkv:%s,wo:%s) dsa=(qkv:%s,wo:%s,idx:%s) "
                "ffn=(dense:%s,sh:%s) lat=(d:%s,u:%s) lmh=%s dlmh=%s mtp_exp=%s\n\n",
                sum_bit(NC_WFMT_BIT_EXP_W1, true, [&](uint32_t bi) { return blocks_[bi].ffn == FfnKind::Moe; }),
                sum_bit(NC_WFMT_BIT_EXP_W2, true, [&](uint32_t bi) { return blocks_[bi].ffn == FfnKind::Moe; }),
                sum_bit(NC_WFMT_BIT_QKV, false, [&](uint32_t bi) { return blocks_[bi].mixer == MixerKind::Gdp; }),
                sum_bit(NC_WFMT_BIT_WO, false, [&](uint32_t bi) { return blocks_[bi].mixer == MixerKind::Gdp; }),
                sum_bit(NC_WFMT_BIT_QKV, false, [&](uint32_t bi) { return blocks_[bi].mixer == MixerKind::Dsa; }),
                sum_bit(NC_WFMT_BIT_WO, false, [&](uint32_t bi) { return blocks_[bi].mixer == MixerKind::Dsa; }),
                sum_bit(NC_WFMT_BIT_IDX, false, [&](uint32_t bi) { return blocks_[bi].mixer == MixerKind::Dsa; }),
                sum_bit(NC_WFMT_BIT_FFN_W1, false, [&](uint32_t bi) { return blocks_[bi].ffn == FfnKind::Dense; }),
                sum_bit(NC_WFMT_BIT_FFN_W1, false, [&](uint32_t bi) { return blocks_[bi].ffn == FfnKind::Moe; }),
                sum_bit(NC_WFMT_BIT_MOE_DOWN, false, [&](uint32_t bi) { return blocks_[bi].ffn == FfnKind::Moe; }),
                sum_bit(NC_WFMT_BIT_MOE_UP, false, [&](uint32_t bi) { return blocks_[bi].ffn == FfnKind::Moe; }),
                fmt_tag(base_cfg_.wfmt_lmhead),
                draft_lmhead_loaded_ ? fmt_tag(base_cfg_.draft_wfmt_lmhead) : "off",
                mtp_loaded_ ? fmt_tag(layers_[NC_MTP_LAYER_IDX].wfmt_expert) : "off");
}

void NcRuntime::load_and_boot(const std::string &ttq_path, TtFirmwareBackend backend, const char *sim_path,
                              bool load_prefill_weights, uint32_t max_blocks_to_load, const std::string &mtp_ttq_path,
                              const std::string &draft_lmhead_ttq_path,
                              // --- S6_VISION ---
                              const std::string &vision_ttq_path
                              // --- /S6_VISION ---
) {
    shutdown();
    blocks_ = parse_blocks();
    ttq_ = std::make_unique<TtqReader>(ttq_path);
    tok_emb_ = ttq_->mmap_tok_embeddings();
    mtp_ttq_.reset();
    draft_lmh_ttq_.reset();
    mtp_loaded_ = false;
    draft_lmhead_loaded_ = false;
    // --- S6_VISION ---
    vis_ttq_.reset();
    vis_loaded_ = false;
    if (!vision_ttq_path.empty()) {
        vis_ttq_ = std::make_unique<TtqReader>(vision_ttq_path);
    }
    // --- /S6_VISION ---
    if (!mtp_ttq_path.empty()) {
        mtp_ttq_ = std::make_unique<TtqReader>(mtp_ttq_path);
        mtp_loaded_ = true;
    }
    if (!draft_lmhead_ttq_path.empty()) {
        draft_lmh_ttq_ = std::make_unique<TtqReader>(draft_lmhead_ttq_path);
        draft_lmhead_loaded_ = true;
    }

    const char *fmax_env = std::getenv("TT_LAB_FORCE_FMAX_MHZ");
    if (fmax_env && *fmax_env) {
        prefill_fmax_mhz_ = uint32_t(std::strtoul(fmax_env, nullptr, 10));
    } else {
        prefill_fmax_mhz_ = 1100u; // Stage 7B 1,000 Hz 4-Gate PSU certified P300 prefill cap
    }
    const char *vis_fmax_env = std::getenv("TT_LAB_VISION_FMAX_MHZ");
    if (vis_fmax_env && *vis_fmax_env) {
        vision_fmax_mhz_ = uint32_t(std::strtoul(vis_fmax_env, nullptr, 10));
    } else if (fmax_env && *fmax_env) {
        vision_fmax_mhz_ = uint32_t(std::strtoul(fmax_env, nullptr, 10));
    } else {
        vision_fmax_mhz_ = 1100u; // Stage 7B 1,000 Hz 4-Gate PSU certified P300 vision cap
    }

    const auto t0 = std::chrono::steady_clock::now();
    sess_.open(backend, sim_path, 4u);
    if (sess_.num_chips() != 4u) {
        throw std::runtime_error("NcRuntime requires 4 chips (TP=4 QB2 quad)");
    }
    if (sess_.is_silicon()) {
        // Ensure decode boots at full 1,350 MHz!
        sess_.apply_dvfs(1350u, true);
    }

    upload_weights(*ttq_, load_prefill_weights, std::min(max_blocks_to_load, kNumBlocks), mtp_ttq_.get(),
                   draft_lmh_ttq_.get(),
                   // --- S6_VISION ---
                   vis_ttq_.get()
                   // --- /S6_VISION ---
    );
    const double upload_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[nc_runtime] 4-chip parallel BAR4 WC load complete in %.2f s (%.2f GiB/s aggregate)\n", upload_s,
                (double(ledger_.routed_experts_bytes + ledger_.dense_decode_bytes + ledger_.dense_prefill_bytes +
                        ledger_.lm_head_bytes + ledger_.draft_lmhead_bytes + ledger_.metadata_bytes +
                        (mtp_loaded_ ? ledger_.mtp_reserve_bytes : 0ull) +
                        (vis_loaded_ ? ledger_.vision_reserve_bytes : 0ull)) *
                 4.0) /
                    (upload_s * 1024.0 * 1024.0 * 1024.0));
    print_memory_ledger();

    boot_trampoline_and_decode();
    profile_enabled_ = (std::getenv("NC_PROFILE") != nullptr);
    booted_ = true;
}

void NcRuntime::upload_weights(TtqReader &rd, bool load_prefill_weights, uint32_t max_blocks_to_load,
                               TtqReader *mtp_rd, TtqReader *draft_lmh_rd,
                               // --- S6_VISION ---
                               TtqReader *vis_rd
                               // --- /S6_VISION ---
) {
    ledger_ = NcMemoryLedger{};
    base_cfg_ = NcDecCfg{};
    arena_.init(0x00100000ull, ledger_.ch_cap_bytes);

    const uint32_t expert_wfmt = ttq_fmt_to_wfmt(rd.header().expert_fmt);
    const uint32_t dense_wfmt = ttq_fmt_to_wfmt(rd.header().dense_fmt);
    const uint32_t lmhead_wfmt = ttq_fmt_to_wfmt(rd.header().lmhead_fmt);

    const auto lmh_ttq_fmt = TtqFormat(rd.header().lmhead_fmt);
    const uint32_t s3072_l = strip_bytes_for_cols(kDim, lmh_ttq_fmt);
    const uint32_t s3072_bfp8 = strip_bytes_for_cols(kDim, TtqFormat::BFP8_STRIP);

    auto fmt_of = [&](const std::string &tname) -> TtqFormat { return TtqFormat(rd.find(tname).format); };
    auto pf_wblk_of = [](TtqFormat fmt) -> uint64_t {
        return (fmt == TtqFormat::BFP4_STRIP) ? 2304ull : 4352ull;
    };
    auto bit_if_bfp4 = [](TtqFormat fmt, uint32_t bit) -> uint32_t {
        return (fmt == TtqFormat::BFP4_STRIP) ? bit : 0u;
    };

    // Per-block actual tensor formats (supports mixed BFP8/BFP4 per projection and per layer!)
    struct BlockFmts {
        TtqFormat qkv = TtqFormat::BFP8_STRIP;
        TtqFormat wo = TtqFormat::BFP8_STRIP;
        TtqFormat idx = TtqFormat::BFP8_STRIP;
        TtqFormat ffn_w1 = TtqFormat::BFP8_STRIP;
        TtqFormat ffn_w2 = TtqFormat::BFP8_STRIP;
        TtqFormat moe_down = TtqFormat::BFP8_STRIP;
        TtqFormat moe_up = TtqFormat::BFP8_STRIP;
        TtqFormat exp_w1 = TtqFormat::BFP8_STRIP;
        TtqFormat exp_w2 = TtqFormat::BFP8_STRIP;
    };
    std::array<BlockFmts, kNumBlocks> bfmts{};
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        const BlockSpec &bs = blocks_[bi];
        const std::string mp = "layers." + std::to_string(bs.mixer_sub) + ".";
        const std::string fp = "layers." + std::to_string(bs.ffn_sub) + ".";
        BlockFmts &bf = bfmts[bi];
        bf.qkv = fmt_of(mp + "attention.wq.weight");
        bf.wo = fmt_of(mp + "attention.wo.weight");
        if (bs.mixer == MixerKind::Gdp) {
            if (fmt_of(mp + "attention.wk.weight") != bf.qkv || fmt_of(mp + "attention.wv.weight") != bf.qkv ||
                fmt_of(mp + "attention.wo_gate.weight") != bf.qkv) {
                throw std::runtime_error("GDP q/k/v/o_gate formats must match in block " + std::to_string(bi));
            }
        } else {
            if (fmt_of(mp + "attention.wk.weight") != bf.qkv || fmt_of(mp + "attention.wv.weight") != bf.qkv) {
                throw std::runtime_error("DSA q/k/v formats must match in block " + std::to_string(bi));
            }
            bf.idx = fmt_of(mp + "attention.indexer.wq_b.weight");
            if (fmt_of(mp + "attention.indexer.wk.weight") != bf.idx) {
                throw std::runtime_error("DSA indexer wq_b/wk formats must match in block " + std::to_string(bi));
            }
        }
        if (bs.ffn == FfnKind::Dense) {
            bf.ffn_w1 = fmt_of(fp + "ffn.ffn.w1.weight");
            bf.ffn_w2 = fmt_of(fp + "ffn.ffn.w2.weight");
        } else if (bs.ffn == FfnKind::Moe) {
            bf.ffn_w1 = fmt_of(fp + "shared_experts.w1.weight");
            bf.ffn_w2 = fmt_of(fp + "shared_experts.w2.weight");
            bf.moe_down = fmt_of(fp + "routed_expert_down_proj.weight");
            bf.moe_up = fmt_of(fp + "routed_expert_up_proj.weight");
            bf.exp_w1 = fmt_of(fp + "experts.0.w1.weight");
            bf.exp_w2 = fmt_of(fp + "experts.0.w2.weight");
        }
    }

    // ------------------------------------------------------------------------
    // Phase 1: Deterministic GDDR6 Arena Layout across all 8 channels (identical on all 4 chips!)
    // ------------------------------------------------------------------------

    // 1a. Overlay bundles + zero buffer + firmware binaries (all 8 channels so all 120 cores load in parallel!)
    tramp_zero_addr_ = arena_.alloc_all8(NC_TRAMP_ZERO_BUF_BYTES);
    tramp_dec_bundle_addr_ = arena_.alloc_all8(pad64(sizeof(NcTrampBundle)));
    tramp_dec_b1_bundle_addr_ = arena_.alloc_all8(pad64(sizeof(NcTrampBundle)));
    tramp_pf_bundle_addr_ = arena_.alloc_all8(pad64(sizeof(NcTrampBundle)));
    dec_brisc_dram_addr_ = arena_.alloc_all8(pad64(sizeof(kBriscNcDecBin)));
    dec_worker_dram_addr_[0] = arena_.alloc_all8(pad64(sizeof(kWorkerNcDecNcriscBin)));
    dec_worker_dram_addr_[1] = arena_.alloc_all8(pad64(sizeof(kWorkerNcDecTrisc0Bin)));
    dec_worker_dram_addr_[2] = arena_.alloc_all8(pad64(sizeof(kWorkerNcDecTrisc1Bin)));
    dec_worker_dram_addr_[3] = arena_.alloc_all8(pad64(sizeof(kWorkerNcDecTrisc2Bin)));
    dec_b1_brisc_dram_addr_ = arena_.alloc_all8(pad64(sizeof(kBriscNcDecB1Bin)));
    dec_b1_worker_dram_addr_[0] = arena_.alloc_all8(pad64(sizeof(kWorkerNcDecB1NcriscBin)));
    dec_b1_worker_dram_addr_[1] = arena_.alloc_all8(pad64(sizeof(kWorkerNcDecB1Trisc0Bin)));
    dec_b1_worker_dram_addr_[2] = arena_.alloc_all8(pad64(sizeof(kWorkerNcDecB1Trisc1Bin)));
    dec_b1_worker_dram_addr_[3] = arena_.alloc_all8(pad64(sizeof(kWorkerNcDecB1Trisc2Bin)));
    pf_brisc_dram_addr_ = arena_.alloc_all8(pad64(sizeof(kBriscNcPfBin)));
    pf_ncrisc_dram_addr_ = arena_.alloc_all8(pad64(sizeof(kNcriscNcPfBin)));
    pf_trisc_dram_addr_[0] = arena_.alloc_all8(pad64(sizeof(kTriscNcPf0Bin)));
    pf_trisc_dram_addr_[1] = arena_.alloc_all8(pad64(sizeof(kTriscNcPf1Bin)));
    pf_trisc_dram_addr_[2] = arena_.alloc_all8(pad64(sizeof(kTriscNcPf2Bin)));
    const uint64_t fw_end_ch = arena_.ch_off[0];
    ledger_.runtime_scratch_bytes += (fw_end_ch - 0x00100000ull) * 8ull;

    // 1b. Routed experts (single-copy 16-row strips, 28 MoE blocks x 512 experts, rotated (s+e)&7)
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        NcLayerDesc &ld = layers_[bi];
        const BlockFmts &bf = bfmts[bi];
        ld = NcLayerDesc{};
        ld.block_idx = bi;
        ld.mixer_kind = (blocks_[bi].mixer == MixerKind::Gdp) ? NC_MIXER_GDP : NC_MIXER_DSA;
        ld.ffn_kind = (blocks_[bi].ffn == FfnKind::Dense)
                          ? NC_FFN_DENSE
                          : ((blocks_[bi].ffn == FfnKind::Moe) ? NC_FFN_MOE : NC_FFN_NONE);
        ld.sub_idx = (blocks_[bi].mixer == MixerKind::Gdp) ? blocks_[bi].gdp_idx : blocks_[bi].dsa_idx;
        ld.wfmt_dense = dense_wfmt;
        ld.wfmt_expert = expert_wfmt;
        ld.wfmt_mask = NC_WFMT_MASK_VALID | bit_if_bfp4(bf.qkv, NC_WFMT_BIT_QKV) | bit_if_bfp4(bf.wo, NC_WFMT_BIT_WO) |
                       bit_if_bfp4(bf.idx, NC_WFMT_BIT_IDX) | bit_if_bfp4(bf.ffn_w1, NC_WFMT_BIT_FFN_W1) |
                       bit_if_bfp4(bf.ffn_w2, NC_WFMT_BIT_FFN_W2) | bit_if_bfp4(bf.moe_down, NC_WFMT_BIT_MOE_DOWN) |
                       bit_if_bfp4(bf.moe_up, NC_WFMT_BIT_MOE_UP) | bit_if_bfp4(bf.exp_w1, NC_WFMT_BIT_EXP_W1) |
                       bit_if_bfp4(bf.exp_w2, NC_WFMT_BIT_EXP_W2);

        if (blocks_[bi].ffn == FfnKind::Moe) {
            const uint64_t w1_ch_bytes = uint64_t(kNumExperts) * 8ull * strip_bytes_for_cols(768u, bf.exp_w1);
            const uint64_t w2_ch_bytes = uint64_t(kNumExperts) * 6ull * strip_bytes_for_cols(1024u, bf.exp_w2);
            ld.moe_exp_w1_addr = arena_.alloc_all8(w1_ch_bytes);
            ld.moe_exp_w2_addr = arena_.alloc_all8(w2_ch_bytes);
            ledger_.routed_experts_bytes += (w1_ch_bytes + w2_ch_bytes) * 8ull;
        }
    }

    // 1c. All non-expert dense decode strips (8-ch striped, exact per-projection format!)
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        NcLayerDesc &ld = layers_[bi];
        const BlockSpec &bs = blocks_[bi];
        const BlockFmts &bf = bfmts[bi];
        if (bs.mixer == MixerKind::Gdp) {
            const uint64_t qkv_ch = 36ull * strip_bytes_for_cols(kDim, bf.qkv); // 288 strips / 8 ch
            const uint64_t wo_ch = 24ull * strip_bytes_for_cols(384u, bf.wo);   // 192 strips / 8 ch
            ld.mixer_qkv_addr = arena_.alloc_all8(qkv_ch);
            ld.mixer_wo_addr = arena_.alloc_all8(wo_ch);
            ledger_.dense_decode_bytes += (qkv_ch + wo_ch) * 8ull;
        } else {
            const uint64_t qkv_ch = 12ull * strip_bytes_for_cols(kDim, bf.qkv); // 96 strips / 8 ch
            const uint64_t wo_ch = 24ull * strip_bytes_for_cols(1024u, bf.wo);  // 192 strips / 8 ch
            const uint64_t idx_ch = 5ull * strip_bytes_for_cols(kDim, bf.idx);  // 32 wq_b + 8 wk = 40 strips / 8 ch
            ld.mixer_qkv_addr = arena_.alloc_all8(qkv_ch);
            ld.mixer_wo_addr = arena_.alloc_all8(wo_ch);
            ld.dsa_idx_proj_addr = arena_.alloc_all8(idx_ch);
            ledger_.dense_decode_bytes += (qkv_ch + wo_ch + idx_ch) * 8ull;
        }

        if (bs.ffn == FfnKind::Dense) {
            const uint64_t w1_ch = 24ull * strip_bytes_for_cols(kDim, bf.ffn_w1); // 192 strips / 8 ch
            const uint64_t w2_ch = 24ull * strip_bytes_for_cols(kDim, bf.ffn_w2); // 192 strips / 8 ch
            ld.ffn_w1_addr = arena_.alloc_all8(w1_ch);
            ld.ffn_w2_addr = arena_.alloc_all8(w2_ch);
            ledger_.dense_decode_bytes += (w1_ch + w2_ch) * 8ull;
        } else if (bs.ffn == FfnKind::Moe) {
            const uint64_t gate_ch = 1ull * s3072_bfp8;                               // router gate is ALWAYS BFP8!
            const uint64_t down_ch = 2ull * strip_bytes_for_cols(kDim, bf.moe_down);  // 12 strips -> 2 slots/ch
            const uint64_t up_ch = 24ull * strip_bytes_for_cols(192u, bf.moe_up);     // 192 strips / 8 ch
            const uint64_t sw1_ch = 8ull * strip_bytes_for_cols(kDim, bf.ffn_w1);     // 64 strips / 8 ch
            const uint64_t sw2_ch = 24ull * strip_bytes_for_cols(1024u, bf.ffn_w2);   // 192 strips / 8 ch
            ld.moe_gate_addr = arena_.alloc_all8(gate_ch);
            ld.moe_down_addr = arena_.alloc_all8(down_ch);
            ld.moe_up_addr = arena_.alloc_all8(up_ch);
            ld.ffn_w1_addr = arena_.alloc_all8(sw1_ch);
            ld.ffn_w2_addr = arena_.alloc_all8(sw2_ch);
            ledger_.dense_decode_bytes += (gate_ch + down_ch + up_ch + sw1_ch + sw2_ch) * 8ull;
        }
    }

    // 1d. LM head (65,536 rows/chip = 4,096 strips = 512 strips/ch)
    const uint64_t lmh_ch = 512ull * s3072_l;
    base_cfg_.lm_head_addr = arena_.alloc_all8(lmh_ch);
    base_cfg_.lm_head_strips_chip = 4096u;
    base_cfg_.wfmt_lmhead = lmhead_wfmt;
    ledger_.lm_head_bytes = lmh_ch * 8ull;

    // 1e. Exact 64x64 2D-mcast prefill non-expert dense weights (always allocated in ledger; uploaded when
    //     load_prefill_weights==true; routed experts stay 100% single-copy with ZERO prefill duplication!)
    //     SP-local replication:
    //       - sp_latent (gate/down/up): +134 MiB/chip -> ALWAYS ON (deletes sc_norm AG, gate AG, z192 A2A!)
    //       - sp_ffn (shared/dense w1/w2): +802 MiB/chip -> ON when expert_fmt != BFP8 (Tier 1b: 10.4 GiB still free;
    //         OFF on Tier 3 all-BFP8 to keep full KV headroom < 31 GiB!)
    prefill_weights_loaded_ = load_prefill_weights;
    const bool pf_sp_latent = true;
    const bool pf_sp_ffn = (rd.header().expert_fmt != uint32_t(TtqFormat::BFP8_STRIP));
    auto alloc_pf_mat = [&](uint32_t n_blocks, uint32_t k_steps, uint64_t blk_b) -> uint32_t {
        const uint64_t per_ch = uint64_t((n_blocks + 7u) >> 3) * k_steps * blk_b;
        ledger_.dense_prefill_bytes += per_ch * 8ull;
        return arena_.alloc_all8(per_ch);
    };
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        NcLayerDesc &ld = layers_[bi];
        const BlockSpec &bs = blocks_[bi];
        const BlockFmts &bf = bfmts[bi];
        ld.pad = ((bs.ffn == FfnKind::Moe && pf_sp_latent) ? kPfFlagSpLatent : 0u) |
                 ((bs.ffn != FfnKind::None && pf_sp_ffn) ? kPfFlagSpFfn : 0u);
        if (bs.mixer == MixerKind::Gdp) {
            ld.pf_qkv_addr = alloc_pf_mat(72u, 48u, pf_wblk_of(bf.qkv)); // 4608 x 3072
            ld.pf_wo_addr = alloc_pf_mat(48u, 6u, pf_wblk_of(bf.wo));    // 3072 x 384
        } else {
            ld.pf_qkv_addr = alloc_pf_mat(24u, 48u, pf_wblk_of(bf.qkv)); // 1536 x 3072
            ld.pf_wo_addr = alloc_pf_mat(48u, 16u, pf_wblk_of(bf.wo));   // 3072 x 1024
            // pf_idx_addr holds wq_b (8 n_blocks = 1/ch) followed by wk (2 n_blocks = 1/ch) -> 2 * 48 blocks/ch
            const uint64_t idx_ch = 2ull * 48ull * pf_wblk_of(bf.idx);
            ld.pf_idx_addr = arena_.alloc_all8(idx_ch);
            ledger_.dense_prefill_bytes += idx_ch * 8ull;
        }
        if (bs.ffn == FfnKind::Dense) {
            const uint32_t ffn_nb = pf_sp_ffn ? 192u : 48u;
            ld.pf_ffn_w1_addr = alloc_pf_mat(ffn_nb, 48u, pf_wblk_of(bf.ffn_w1));
            ld.pf_ffn_w2_addr = alloc_pf_mat(48u, ffn_nb, pf_wblk_of(bf.ffn_w2));
        } else if (bs.ffn == FfnKind::Moe) {
            const uint32_t gate_nb = pf_sp_latent ? 8u : 2u;
            const uint32_t lat_nb = pf_sp_latent ? 12u : 3u;
            const uint32_t sh_nb = pf_sp_ffn ? 64u : 16u;
            ld.pf_moe_gate_addr = alloc_pf_mat(gate_nb, 48u, 4352ull);                  // ALWAYS BFP8 (FP32 out!)
            ld.pf_moe_down_addr = alloc_pf_mat(lat_nb, 48u, pf_wblk_of(bf.moe_down));
            ld.pf_moe_up_addr = alloc_pf_mat(48u, lat_nb, pf_wblk_of(bf.moe_up));
            ld.pf_ffn_w1_addr = alloc_pf_mat(sh_nb, 48u, pf_wblk_of(bf.ffn_w1));
            ld.pf_ffn_w2_addr = alloc_pf_mat(48u, sh_nb, pf_wblk_of(bf.ffn_w2));
        }
    }

    // 1f. GDP live FP32 SSM states (32 layers x 40 slots [5/user zero-copy spec rollback] x 12 slices/ch x 2,048 B)
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        if (blocks_[bi].mixer == MixerKind::Gdp) {
            const uint32_t stride_ch = 12u * 2048u; // 24,576 B/slot/ch
            layers_[bi].state_primary_stride = stride_ch;
            layers_[bi].state_primary_addr = arena_.alloc_all8(uint64_t(NC_GDP_TOTAL_SLOTS) * stride_ch);
            ledger_.gdp_live_bytes += uint64_t(NC_GDP_TOTAL_SLOTS) * stride_ch * 8ull;
        }
    }

    // 1g. Stage 3 MTP Drafter weights (loaded from sidecar TTQ or explicit 0.85 GiB reserve),
    //     optional along-K BFP4 draft LM head (108 MiB/chip), Stage 6 Vision (0.41 GiB), GDP snaps (435 MiB)
    layers_[NC_MTP_LAYER_IDX] = NcLayerDesc{};
    if (mtp_rd != nullptr) {
        const uint32_t mtp_den_wfmt = ttq_fmt_to_wfmt(mtp_rd->header().dense_fmt);
        const uint32_t mtp_exp_wfmt = ttq_fmt_to_wfmt(mtp_rd->header().expert_fmt);
        const auto mtp_den_fmt = TtqFormat(mtp_rd->header().dense_fmt);
        const auto mtp_exp_fmt = TtqFormat(mtp_rd->header().expert_fmt);
        const uint32_t ms3072_d = strip_bytes_for_cols(kDim, mtp_den_fmt);
        const uint32_t ms1536_d = strip_bytes_for_cols(1536u, mtp_den_fmt);
        const uint32_t ms1024_d = strip_bytes_for_cols(1024u, mtp_den_fmt);
        const uint32_t ms192_d = strip_bytes_for_cols(192u, mtp_den_fmt);
        const uint32_t ms768_e = strip_bytes_for_cols(768u, mtp_exp_fmt);
        const uint32_t ms1024_e = strip_bytes_for_cols(1024u, mtp_exp_fmt);
        const uint64_t mtp_pf_wblk = (mtp_den_wfmt == NC_WFMT_BFP4) ? 2304ull : 4352ull;

        NcLayerDesc &mld = layers_[NC_MTP_LAYER_IDX];
        mld.block_idx = NC_MTP_LAYER_IDX;
        mld.mixer_kind = NC_MIXER_DSA;
        mld.ffn_kind = NC_FFN_MOE;
        mld.sub_idx = 8u; // 9th unified DSA KV layer
        mld.wfmt_dense = mtp_den_wfmt;
        mld.wfmt_expert = mtp_exp_wfmt;

        const uint64_t mtp_start_ch = arena_.ch_off[0];
        // Routed experts (512 experts x single-copy rotated strips)
        mld.moe_exp_w1_addr = arena_.alloc_all8(uint64_t(kNumExperts) * 8ull * ms768_e);
        mld.moe_exp_w2_addr = arena_.alloc_all8(uint64_t(kNumExperts) * 6ull * ms1024_e);
        // mtp_linear [3072, 6144] RowParallel (192 strips x 96 K-tiles/chip -> 24 strips/ch)
        base_cfg_.mtp_linear_addr = arena_.alloc_all8(24ull * ms1536_d);
        // DSA + MoE decode strips
        mld.mixer_qkv_addr = arena_.alloc_all8(12ull * ms3072_d);    // 96 strips / 8
        mld.mixer_wo_addr = arena_.alloc_all8(24ull * ms1024_d);     // 192 strips / 8
        mld.dsa_idx_proj_addr = arena_.alloc_all8(5ull * ms3072_d); // 40 strips / 8
        mld.moe_gate_addr = arena_.alloc_all8(1ull * s3072_bfp8);   // router gate is ALWAYS BFP8!
        mld.moe_down_addr = arena_.alloc_all8(2ull * ms3072_d);     // 12 strips -> 2/ch
        mld.moe_up_addr = arena_.alloc_all8(24ull * ms192_d);        // 192 strips / 8
        mld.ffn_w1_addr = arena_.alloc_all8(8ull * ms3072_d);        // 64 strips / 8
        mld.ffn_w2_addr = arena_.alloc_all8(24ull * ms1024_d);       // 192 strips / 8
        // 64x64 prefill dense weights for MTP prefill (KV-only + full 1L Hard Law #6 parity)
        auto alloc_mtp_pf = [&](uint32_t n_blocks, uint32_t k_steps) -> uint32_t {
            const uint64_t per_ch = uint64_t((n_blocks + 7u) >> 3) * k_steps * mtp_pf_wblk;
            return arena_.alloc_all8(per_ch);
        };
        base_cfg_.pf_mtp_linear_addr = alloc_mtp_pf(48u, 24u); // 3072 x 1536
        mld.pf_qkv_addr = alloc_mtp_pf(24u, 48u);              // 1536 x 3072
        mld.pf_wo_addr = alloc_mtp_pf(48u, 16u);               // 3072 x 1024
        mld.pf_idx_addr = arena_.alloc_all8(2ull * 48ull * mtp_pf_wblk);
        mld.pf_moe_gate_addr = arena_.alloc_all8(48ull * 4352ull); // 128 x 3072 ALWAYS BFP8 (FP32 out!)
        mld.pf_moe_down_addr = alloc_mtp_pf(3u, 48u);              // 192 x 3072
        mld.pf_moe_up_addr = alloc_mtp_pf(48u, 3u);            // 3072 x 192
        mld.pf_ffn_w1_addr = alloc_mtp_pf(16u, 48u);           // 1024 x 3072
        mld.pf_ffn_w2_addr = alloc_mtp_pf(48u, 16u);           // 3072 x 1024
        ledger_.mtp_reserve_bytes = (arena_.ch_off[0] - mtp_start_ch) * 8ull;
    } else {
        const uint64_t mtp_ch = pad64_u64((uint64_t(850ull) * 1024ull * 1024ull + 7ull) / 8ull);
        (void)arena_.alloc_all8(mtp_ch);
        ledger_.mtp_reserve_bytes = mtp_ch * 8ull;
    }

    if (draft_lmh_rd != nullptr) {
        const auto dlmh_fmt = TtqFormat(draft_lmh_rd->header().lmhead_fmt);
        const uint32_t dlmh_sb = strip_bytes_for_cols(kDim, dlmh_fmt);
        const uint64_t dlmh_ch = 512ull * dlmh_sb; // 4096 strips / 8 ch
        base_cfg_.draft_lm_head_addr = arena_.alloc_all8(dlmh_ch);
        base_cfg_.draft_wfmt_lmhead = ttq_fmt_to_wfmt(draft_lmh_rd->header().lmhead_fmt);
        ledger_.draft_lmhead_bytes = dlmh_ch * 8ull;
    } else {
        base_cfg_.draft_lm_head_addr = 0u;
        base_cfg_.draft_wfmt_lmhead = lmhead_wfmt;
        ledger_.draft_lmhead_bytes = 0u;
    }

    // --- S6_VISION ---
    if (vis_rd != nullptr) {
        const char *ftp = std::getenv("NC_VIS_FORCE_TP");
        const bool force_tp = (ftp != nullptr && ftp[0] == '1');
        const bool vis_sp = !force_tp && (TtqFormat(rd.header().expert_fmt) != TtqFormat::BFP8_STRIP);
        alloc_vision_arena(*vis_rd, vis_sp);
    } else {
        const uint64_t vis_ch = pad64_u64((uint64_t(410ull) * 1024ull * 1024ull + 7ull) / 8ull);
        (void)arena_.alloc_all8(vis_ch);
        ledger_.vision_reserve_bytes = vis_ch * 8ull;
    }
    // --- /S6_VISION ---
    // Stage 8A: 65-slot on-device CoW prefix-cache GDP snapshot pool (0..63 cache + 64 permanently zeroed template)
    //           32 GDP layers x (24,576 B SSM + 4,608 B conv) = 933,888 B/slot/ch (7.125 MiB/slot/chip)
    constexpr uint32_t kNumSnapSlots = 65u;
    constexpr uint64_t kGdpSnapSlotCh = 32ull * (24576ull + 4608ull); // 933,888 B (exact 64B multiple)
    const uint64_t gdp_snap_ch = pad64_u64(uint64_t(kNumSnapSlots) * kGdpSnapSlotCh);
    base_cfg_.num_snap_slots = kNumSnapSlots;
    base_cfg_.gdp_snap_dram_addr = arena_.alloc_all8(gdp_snap_ch);
    ledger_.gdp_snap_reserve_bytes = gdp_snap_ch * 8ull;

    // 1h. Unified 9-layer DSA Paged BFP8 KV+Indexer pool (8 backbone + 1 MTP drafter layer)
    //     Each 256-tok page = 16 blocks x 10,880 B = 2 blocks/ch x 10,880 B = 21,760 B/ch/layer!
    //     Reserve 128 MiB on ch0 at the tail for metadata + 40-slot GDP conv + 24-slot DSA tails +
    //     65-slot DSA snaps (11.8 MiB) + grammar masks (192 KiB) + C=4096 scratch + snaps!
    constexpr uint32_t kDsaPageChBytes = 2u * NC_DSA_BLK_BYTES; // 21,760 B/ch/page
    constexpr uint32_t kMaxKvPages = 6144u;                     // 1,572,864 max KV tokens (exact B=8 L1-safe ceiling: 8*6144*4B=192 KiB)
    static_assert(kMaxKvPages <= 6144u, "kMaxKvPages must stay <= 6144 so B=8 page tables fit in 192 KiB NC_DEC_Y_L1_ADDR");
    constexpr uint64_t kCh0TailBudget = 128ull * 1024ull * 1024ull;
    const uint64_t avail_ch = (arena_.ch_cap > arena_.ch_off[0] + kCh0TailBudget)
                                  ? (arena_.ch_cap - arena_.ch_off[0] - kCh0TailBudget)
                                  : 0ull;
    const uint64_t per_page_9l_ch = 9ull * uint64_t(kDsaPageChBytes);
    const uint32_t max_pages = uint32_t(std::min<uint64_t>(kMaxKvPages, avail_ch / per_page_9l_ch));
    if (max_pages < 32u) {
        throw std::runtime_error("Insufficient GDDR6 headroom for 9-layer DSA KV+Indexer pool");
    }
    ledger_.max_kv_pages = max_pages;
    ledger_.max_kv_tokens = max_pages * NC_DSA_PAGE_TOKS;
    ledger_.dsa_kv_layers_reserved = 9u;
    const uint64_t dsa_layer_ch = uint64_t(max_pages) * kDsaPageChBytes;
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        if (blocks_[bi].mixer == MixerKind::Dsa) {
            layers_[bi].state_primary_stride = kDsaPageChBytes;
            layers_[bi].state_primary_addr = arena_.alloc_all8(dsa_layer_ch);
            ledger_.dsa_kv_pool_bytes += dsa_layer_ch * 8ull;
        }
    }
    // 9th KV layer for Stage 3 MTP drafter (layers_[40])!
    layers_[NC_MTP_LAYER_IDX].state_primary_stride = kDsaPageChBytes;
    layers_[NC_MTP_LAYER_IDX].state_primary_addr = arena_.alloc_all8(dsa_layer_ch);
    ledger_.dsa_kv_pool_bytes += dsa_layer_ch * 8ull;

    // 1i. Logits output buffers (target + draft) + 8-ch striped prefill scratch + embed + hidden buffers
    //     Combined pf_scratch (416 MiB) + pf_hidden (24 MiB) + pf_embed (24 MiB) = 464 MiB/chip <= 560 MiB/chip!
    base_cfg_.logits_out_dram_addr = arena_.alloc_all8(512ull * 2048ull);
    base_cfg_.draft_logits_dram_addr = arena_.alloc_all8(512ull * 2048ull);
    constexpr uint64_t kPfScrChBytes = uint64_t(NC_PF_SCRATCH_CH_BYTES); // 52 MiB/ch = 416 MiB/chip
    base_cfg_.pf_scratch_dram_addr = arena_.alloc_all8(kPfScrChBytes);
    const uint64_t pf_hid_ch = uint64_t(NC_PF_MAX_CHUNK / 8u) * kDim * 2ull; // 3 MiB/ch = 24 MiB/chip
    base_cfg_.pf_hidden_dram_addr = arena_.alloc_all8(pf_hid_ch);
    base_cfg_.pf_embed_dram_addr = arena_.alloc_all8(pf_hid_ch);             // 8-ch striped (3 MiB/ch = 24 MiB/chip!)
    ledger_.runtime_scratch_bytes += (2ull * 512ull * 2048ull + kPfScrChBytes + 2ull * pf_hid_ch) * 8ull;

    // 1j. Channel-0 allocations (metadata, 40-slot GDP conv states, 24-slot DSA tails, page table, buffers)
    const uint64_t ch0_meta_start = arena_.ch_off[0];
    // Pre-size each block's packed metadata blob (EVERY field 64B-aligned for Blackhole GDDR6!)
    std::vector<uint32_t> meta_sizes(NC_TOTAL_LAYERS, 0u);
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        uint32_t sz = pad64(sizeof(NcBlockMetaHdr));
        sz += pad64(kDim * 4u); // attn_norm
        if (blocks_[bi].ffn != FfnKind::None) {
            sz += pad64(kDim * 4u); // ffn_norm
        }
        if (blocks_[bi].ffn == FfnKind::Moe) {
            sz += pad64(kDim * 4u);          // sc_norm
            sz += pad64(kNumExperts * 4u);   // router_biases
            sz += pad64(kMoeLatentDim * 4u); // routed_expert_norm
        }
        if (blocks_[bi].mixer == MixerKind::Gdp) {
            sz += 64u;                    // A_log
            sz += 64u;                    // dt_bias
            sz += pad64(384u * 4u);       // o_norm (6 heads * 64)
            sz += pad64(4224u * 4u * 4u); // q/k/v conv1d weights [66][4][64] FP32
            sz += pad64(32u * kDim * 2u); // w_decay[6] + w_beta[18] pre-tiled 2 x [192][16][16] BF16 (192 KiB)
        } else {
            sz += pad64(kDim * 4u) * 2u;  // q_input_norm w + b
            sz += pad64(128u * 4u) * 2u;  // k_norm w + b
            sz += pad64(4u * kDim * 2u);  // weights_proj BF16
        }
        sz = pad64(sz);
        meta_sizes[bi] = sz;
        layers_[bi].meta_dram_addr = arena_.alloc_ch0(sz);
        layers_[bi].meta_bytes = sz;
    }
    if (mtp_rd != nullptr) {
        uint32_t sz = pad64(sizeof(NcBlockMetaHdr));
        sz += pad64(kDim * 4u) * 6u;     // attn_norm, ffn_norm, sc_norm, mtp_norm_e, mtp_norm_h, mtp_norm
        sz += pad64(kNumExperts * 4u);   // router_biases
        sz += pad64(kMoeLatentDim * 4u); // routed_expert_norm
        sz += pad64(kDim * 4u) * 2u;     // q_input_norm w + b
        sz += pad64(128u * 4u) * 2u;     // k_norm w + b
        sz += pad64(4u * kDim * 2u);     // weights_proj BF16
        sz = pad64(sz);
        meta_sizes[NC_MTP_LAYER_IDX] = sz;
        layers_[NC_MTP_LAYER_IDX].meta_dram_addr = arena_.alloc_ch0(sz);
        layers_[NC_MTP_LAYER_IDX].meta_bytes = sz;
    }
    base_cfg_.final_meta_addr = arena_.alloc_ch0(pad64(64u + kDim * 4u));
    ledger_.metadata_bytes = arena_.ch_off[0] - ch0_meta_start;

    // GDP conv states (40 slots/layer, 8-ch striped!) + DSA tails (24 slots/layer x 9 layers incl. MTP) on ch0
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        if (blocks_[bi].mixer == MixerKind::Gdp) {
            const uint32_t conv_slot_ch_b = 9u * 512u; // 4,608 B/ch/slot across all 8 DRAM ch (36,864 B total)
            layers_[bi].state_aux_stride = conv_slot_ch_b;
            layers_[bi].state_aux_addr = arena_.alloc_all8(uint64_t(NC_GDP_TOTAL_SLOTS) * conv_slot_ch_b);
            ledger_.gdp_live_bytes += uint64_t(NC_GDP_TOTAL_SLOTS) * conv_slot_ch_b * 8ull;
        } else {
            const uint32_t tail_slot_b = 20480u; // 20 KiB (multiple of 64)
            layers_[bi].state_aux_stride = tail_slot_b;
            layers_[bi].state_aux_addr = arena_.alloc_ch0(uint64_t(NC_DSA_TAIL_SLOTS) * tail_slot_b);
            ledger_.dsa_kv_pool_bytes += uint64_t(NC_DSA_TAIL_SLOTS) * tail_slot_b;
        }
    }
    {
        const uint32_t tail_slot_b = 20480u;
        layers_[NC_MTP_LAYER_IDX].state_aux_stride = tail_slot_b;
        layers_[NC_MTP_LAYER_IDX].state_aux_addr = arena_.alloc_ch0(uint64_t(NC_DSA_TAIL_SLOTS) * tail_slot_b);
        ledger_.dsa_kv_pool_bytes += uint64_t(NC_DSA_TAIL_SLOTS) * tail_slot_b;
    }

    const uint64_t ch0_rt_start = arena_.ch_off[0];
    const uint32_t default_pages_per_slot = max_pages / NC_MAX_BATCH;
    active_batch_pages_ = default_pages_per_slot;
    base_cfg_.max_pages_per_user = max_pages; // 1,024 pages = 4,096 B/user (full 256K capacity at B=1!)
    base_cfg_.page_table_addr = arena_.alloc_ch0(pad64_u64(uint64_t(NC_MAX_BATCH) * max_pages * 4u));
    base_cfg_.embed_in_dram_addr = arena_.alloc_ch0(pad64(32u * kDim * 2u));
    base_cfg_.mtp_hidden_dram_addr = arena_.alloc_ch0(pad64(NC_MAX_M * kDim * 2u));
    base_cfg_.mtp_step_h_dram_addr = arena_.alloc_ch0(pad64(NC_MAX_M * kDim * 2u));
    base_cfg_.top64_out_dram_addr = arena_.alloc_ch0(pad64(NC_TOP64_DRAM_BYTES));
    base_cfg_.grammar_mask_dram_addr = arena_.alloc_ch0(pad64(24u * 8192u)); // 192 KiB (24 rows x 4096 strips x u16)
    constexpr uint64_t kDsaSnapSlotB = 9ull * 20480ull + uint64_t(kDim) * 2ull; // 190,464 B (exact 64B multiple)
    base_cfg_.dsa_snap_dram_addr = arena_.alloc_ch0(pad64_u64(uint64_t(kNumSnapSlots) * kDsaSnapSlotB));
    ledger_.gdp_snap_reserve_bytes += pad64_u64(uint64_t(kNumSnapSlots) * kDsaSnapSlotB);
    base_cfg_.scratch_dram_addr = arena_.alloc_ch0(16ull * 1024ull * 1024ull);
    base_cfg_.snap_dram_addr = arena_.alloc_ch0(pad64(41u * NC_STREAMS * kDim * 4u));
    ledger_.runtime_scratch_bytes += arena_.ch_off[0] - ch0_rt_start;

    // Permanently zero snapshot template slot 64 (used by zero_slot_fast for 0.04 ms on-device slot resets!)
    {
        const uint32_t zero_slot = kNumSnapSlots - 1u;
        const std::vector<uint8_t> z_gdp(kGdpSnapSlotCh, 0u);
        const std::vector<uint8_t> z_dsa(kDsaSnapSlotB, 0u);
        const uint32_t gdp_dst = base_cfg_.gdp_snap_dram_addr + zero_slot * uint32_t(kGdpSnapSlotCh);
        const uint32_t dsa_dst = base_cfg_.dsa_snap_dram_addr + zero_slot * uint32_t(kDsaSnapSlotB);
        for (size_t r = 0; r < sess_.num_chips(); ++r) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.write_dram(r, ch, gdp_dst, z_gdp.data(), z_gdp.size());
            }
            sess_.write_dram(r, 0u, dsa_dst, z_dsa.data(), z_dsa.size());
        }
    }

    ledger_.total_per_chip_bytes = 0u;
    for (int ch = 0; ch < 8; ++ch) {
        ledger_.total_per_chip_bytes += (arena_.ch_off[ch] - 0x00100000ull);
    }

    // ------------------------------------------------------------------------
    // Phase 2: Parallel 4-chip BAR4 WC upload (1 host thread per chip!)
    // ------------------------------------------------------------------------
    // Pre-read final readout metadata once (norm.weight at +64 B -> 64B DRAM aligned!)
    std::vector<uint8_t> final_meta_blob(pad64(64u + kDim * 4u), 0u);
    {
        const auto rl = rd.read_f32("wide_residual_readout.read_logit");
        const auto nw = rd.read_f32("norm.weight");
        std::memcpy(final_meta_blob.data(), rl.data(), 3u * sizeof(float));
        std::memcpy(final_meta_blob.data() + 64u, nw.data(), kDim * sizeof(float));
    }

    // Disjoint contiguous page table for slots 0..7 (default B=8 -> 128 pages/slot; re-partitionable up to 1,024 at B=1!)
    std::vector<uint32_t> page_table(size_t(NC_MAX_BATCH) * max_pages, 0u);
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        slot_page_base_[u] = u * default_pages_per_slot;
        for (uint32_t p = 0u; p < default_pages_per_slot; ++p) {
            page_table[size_t(u) * max_pages + p] = u * default_pages_per_slot + p;
        }
    }

    // Prepare nc_tramp DRAM overlay bundle for overlay_decode
    std::vector<uint8_t> zero_buf(NC_TRAMP_ZERO_BUF_BYTES, 0u);
    std::vector<uint8_t> brisc_pad(pad64(sizeof(kBriscNcDecBin)), 0u);
    std::memcpy(brisc_pad.data(), kBriscNcDecBin, sizeof(kBriscNcDecBin));
    std::array<std::vector<uint8_t>, 4> worker_pad;
    const uint8_t *w_ptrs[4] = {kWorkerNcDecNcriscBin, kWorkerNcDecTrisc0Bin, kWorkerNcDecTrisc1Bin,
                                kWorkerNcDecTrisc2Bin};
    const size_t w_szs[4] = {sizeof(kWorkerNcDecNcriscBin), sizeof(kWorkerNcDecTrisc0Bin), sizeof(kWorkerNcDecTrisc1Bin),
                             sizeof(kWorkerNcDecTrisc2Bin)};
    for (int i = 0; i < 4; ++i) {
        worker_pad[i].assign(pad64(w_szs[i]), 0u);
        std::memcpy(worker_pad[i].data(), w_ptrs[i], w_szs[i]);
    }

    NcTrampBundle dec_bundle{};
    dec_bundle.overlay_id = NC_TRAMP_OVL_DECODE;
    dec_bundle.zero_dram_addr = tramp_zero_addr_;
    dec_bundle.entry_pc = 0x00000u;
    dec_bundle.ncrisc_pc = NC_TRAMP_PC_NONE;
    dec_bundle.trisc_pc[0] = NC_TRAMP_PC_NONE;
    dec_bundle.trisc_pc[1] = NC_TRAMP_PC_NONE;
    dec_bundle.trisc_pc[2] = NC_TRAMP_PC_NONE;
    dec_bundle.num_zeros = 4u;
    dec_bundle.zeros[0] = {NC_DEC_SYNC_GO_ADDR, 64u};      // SYNC_GO (preserves ETH_DONE @ 0x3B040 & ETH_TRIG @ 0x3B080!)
    dec_bundle.zeros[1] = {NC_DEC_SYNC_ARR_ADDR, 0x0F00u}; // SYNC_ARR + SCALAR
    dec_bundle.zeros[2] = {NC_DEC_CMD_ADDR, 0x0400u};      // NcDecCmd
    dec_bundle.zeros[3] = {NC_DEC_MB_ADDR, 0x1000u};       // NcDecMailbox
    dec_bundle.num_loads = 5u;
    dec_bundle.loads[0] = {0x00000u, dec_brisc_dram_addr_, uint32_t(brisc_pad.size()), 0u};
    dec_bundle.loads[1] = {NC_DEC2_NCRISC_ADDR, dec_worker_dram_addr_[0], uint32_t(worker_pad[0].size()), 0u};
    dec_bundle.loads[2] = {NC_DEC2_TRISC0_ADDR, dec_worker_dram_addr_[1], uint32_t(worker_pad[1].size()), 0u};
    dec_bundle.loads[3] = {NC_DEC2_TRISC1_ADDR, dec_worker_dram_addr_[2], uint32_t(worker_pad[2].size()), 0u};
    dec_bundle.loads[4] = {NC_DEC2_TRISC2_ADDR, dec_worker_dram_addr_[3], uint32_t(worker_pad[3].size()), 0u};

    // Prepare nc_tramp DRAM overlay bundle for overlay_decode_b1 (M <= 4 fast low-latency path)
    std::vector<uint8_t> brisc_b1_pad(pad64(sizeof(kBriscNcDecB1Bin)), 0u);
    std::memcpy(brisc_b1_pad.data(), kBriscNcDecB1Bin, sizeof(kBriscNcDecB1Bin));
    std::array<std::vector<uint8_t>, 4> worker_b1_pad;
    const uint8_t *wb1_ptrs[4] = {kWorkerNcDecB1NcriscBin, kWorkerNcDecB1Trisc0Bin, kWorkerNcDecB1Trisc1Bin,
                                  kWorkerNcDecB1Trisc2Bin};
    const size_t wb1_szs[4] = {sizeof(kWorkerNcDecB1NcriscBin), sizeof(kWorkerNcDecB1Trisc0Bin),
                               sizeof(kWorkerNcDecB1Trisc1Bin), sizeof(kWorkerNcDecB1Trisc2Bin)};
    for (int i = 0; i < 4; ++i) {
        worker_b1_pad[i].assign(pad64(wb1_szs[i]), 0u);
        std::memcpy(worker_b1_pad[i].data(), wb1_ptrs[i], wb1_szs[i]);
    }
    NcTrampBundle dec_b1_bundle = dec_bundle;
    dec_b1_bundle.overlay_id = NC_TRAMP_OVL_DECODE_B1;
    dec_b1_bundle.loads[0] = {0x00000u, dec_b1_brisc_dram_addr_, uint32_t(brisc_b1_pad.size()), 0u};
    dec_b1_bundle.loads[1] = {NC_DEC2_NCRISC_ADDR, dec_b1_worker_dram_addr_[0], uint32_t(worker_b1_pad[0].size()), 0u};
    dec_b1_bundle.loads[2] = {NC_DEC2_TRISC0_ADDR, dec_b1_worker_dram_addr_[1], uint32_t(worker_b1_pad[1].size()), 0u};
    dec_b1_bundle.loads[3] = {NC_DEC2_TRISC1_ADDR, dec_b1_worker_dram_addr_[2], uint32_t(worker_b1_pad[2].size()), 0u};
    dec_b1_bundle.loads[4] = {NC_DEC2_TRISC2_ADDR, dec_b1_worker_dram_addr_[3], uint32_t(worker_b1_pad[3].size()), 0u};

    // Prepare nc_tramp DRAM overlay bundle for overlay_prefill (5-RISC: BRISC + NCRISC + TRISC0..2!)
    std::vector<uint8_t> pf_brisc_pad(pad64(sizeof(kBriscNcPfBin)), 0u);
    std::memcpy(pf_brisc_pad.data(), kBriscNcPfBin, sizeof(kBriscNcPfBin));
    std::vector<uint8_t> pf_ncrisc_pad(pad64(sizeof(kNcriscNcPfBin)), 0u);
    std::memcpy(pf_ncrisc_pad.data(), kNcriscNcPfBin, sizeof(kNcriscNcPfBin));
    std::array<std::vector<uint8_t>, 3> pf_trisc_pad;
    const uint8_t *pft_ptrs[3] = {kTriscNcPf0Bin, kTriscNcPf1Bin, kTriscNcPf2Bin};
    const size_t pft_szs[3] = {sizeof(kTriscNcPf0Bin), sizeof(kTriscNcPf1Bin), sizeof(kTriscNcPf2Bin)};
    for (int i = 0; i < 3; ++i) {
        pf_trisc_pad[i].assign(pad64(pft_szs[i]), 0u);
        std::memcpy(pf_trisc_pad[i].data(), pft_ptrs[i], pft_szs[i]);
    }
    NcTrampBundle pf_bundle{};
    pf_bundle.overlay_id = NC_TRAMP_OVL_PREFILL;
    pf_bundle.zero_dram_addr = tramp_zero_addr_;
    pf_bundle.entry_pc = 0x00000u;
    pf_bundle.ncrisc_pc = NC_TRAMP_PC_NONE;
    pf_bundle.trisc_pc[0] = NC_TRAMP_PC_NONE;
    pf_bundle.trisc_pc[1] = NC_TRAMP_PC_NONE;
    pf_bundle.trisc_pc[2] = NC_TRAMP_PC_NONE;
    pf_bundle.num_zeros = 4u;
    pf_bundle.zeros[0] = {NC_DEC_SYNC_GO_ADDR, 64u};      // Preserves ETH_DONE @ 0x3B040 & ETH_TRIG @ 0x3B080!
    pf_bundle.zeros[1] = {NC_DEC_SYNC_ARR_ADDR, 0x0F00u}; // SYNC_ARR + SCALAR
    pf_bundle.zeros[2] = {NC_DEC_CMD_ADDR, 0x0400u};      // NcDecCmd
    pf_bundle.zeros[3] = {NC_DEC_MB_ADDR, 0x1000u};       // NcDecMailbox
    pf_bundle.num_loads = 5u;
    // --- S5B_V2_PREFILL ---
    pf_bundle.loads[0] = {0x00000u, pf_brisc_dram_addr_, uint32_t(pf_brisc_pad.size()), 0u};
    pf_bundle.loads[1] = {NC_PF_TRISC0_ADDR, pf_trisc_dram_addr_[0], uint32_t(pf_trisc_pad[0].size()), 0u};
    pf_bundle.loads[2] = {NC_PF_TRISC1_ADDR, pf_trisc_dram_addr_[1], uint32_t(pf_trisc_pad[1].size()), 0u};
    pf_bundle.loads[3] = {NC_PF_TRISC2_ADDR, pf_trisc_dram_addr_[2], uint32_t(pf_trisc_pad[2].size()), 0u};
    pf_bundle.loads[4] = {NC_PF_NCRISC_ADDR, pf_ncrisc_dram_addr_, uint32_t(pf_ncrisc_pad.size()), 0u};
    // --- END S5B_V2_PREFILL ---

    std::atomic<int> err_flag{0};
    std::string err_msg;

    auto upload_chip = [&](size_t r) {
        try {
            const uint32_t chip_rank = uint32_t(r);

            // Overlay binaries + zero buffer onto all 8 channels
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.write_dram(r, ch, tramp_zero_addr_, zero_buf.data(), zero_buf.size());
                sess_.write_dram(r, ch, tramp_dec_bundle_addr_, &dec_bundle, sizeof(dec_bundle));
                sess_.write_dram(r, ch, tramp_dec_b1_bundle_addr_, &dec_b1_bundle, sizeof(dec_b1_bundle));
                sess_.write_dram(r, ch, tramp_pf_bundle_addr_, &pf_bundle, sizeof(pf_bundle));
                sess_.write_dram(r, ch, dec_brisc_dram_addr_, brisc_pad.data(), brisc_pad.size());
                for (int wi = 0; wi < 4; ++wi) {
                    sess_.write_dram(r, ch, dec_worker_dram_addr_[wi], worker_pad[wi].data(), worker_pad[wi].size());
                }
                sess_.write_dram(r, ch, dec_b1_brisc_dram_addr_, brisc_b1_pad.data(), brisc_b1_pad.size());
                for (int wi = 0; wi < 4; ++wi) {
                    sess_.write_dram(r, ch, dec_b1_worker_dram_addr_[wi], worker_b1_pad[wi].data(),
                                     worker_b1_pad[wi].size());
                }
                sess_.write_dram(r, ch, pf_brisc_dram_addr_, pf_brisc_pad.data(), pf_brisc_pad.size());
                sess_.write_dram(r, ch, pf_ncrisc_dram_addr_, pf_ncrisc_pad.data(), pf_ncrisc_pad.size());
                for (int ti = 0; ti < 3; ++ti) {
                    sess_.write_dram(r, ch, pf_trisc_dram_addr_[ti], pf_trisc_pad[ti].data(), pf_trisc_pad[ti].size());
                }
            }

            // Static channel-0 tables
            sess_.write_dram(r, 0u, base_cfg_.final_meta_addr, final_meta_blob.data(), final_meta_blob.size());
            sess_.write_dram(r, 0u, base_cfg_.page_table_addr, page_table.data(),
                             page_table.size() * sizeof(uint32_t));

            // LM Head (65,536 rows/chip = 4,096 strips starting at chip_rank * 4096)
            upload_row_sliced_strips(sess_, r, rd, rd.find("output.weight"), chip_rank * 4096u, 4096u,
                                     base_cfg_.lm_head_addr, 0u);

            // Reusable buffers for routed expert streaming (sized for worst-case BFP8 strip)
            const uint32_t max_s768_e = strip_bytes_for_cols(768u, TtqFormat::BFP8_STRIP);
            const uint32_t max_s1024_e = strip_bytes_for_cols(1024u, TtqFormat::BFP8_STRIP);
            std::vector<uint8_t> exp_raw_w1(size_t(64u) * max_s768_e);
            std::vector<uint8_t> exp_raw_w2(size_t(48u) * strip_bytes_for_cols(kMoeExpertInter, TtqFormat::BFP8_STRIP));
            std::vector<uint8_t> exp_slice_tmp(max_s1024_e);

            // Per-block upload
            for (uint32_t bi = 0u; bi < max_blocks_to_load; ++bi) {
                const BlockSpec &bs = blocks_[bi];
                const NcLayerDesc &ld = layers_[bi];
                const BlockFmts &bf = bfmts[bi];
                const std::string mp = "layers." + std::to_string(bs.mixer_sub) + ".";
                const std::string fp = "layers." + std::to_string(bs.ffn_sub) + ".";

                // 1. Metadata blob for block `bi` (every field 64B-aligned!)
                std::vector<uint8_t> meta(meta_sizes[bi], 0u);
                NcBlockMetaHdr mh{};
                uint32_t cursor = pad64(sizeof(NcBlockMetaHdr));
                auto push_bytes = [&](const void *src, size_t nb) -> uint32_t {
                    cursor = pad64(cursor);
                    const uint32_t o = cursor;
                    std::memcpy(meta.data() + o, src, nb);
                    cursor = pad64(cursor + nb);
                    return o;
                };

                {
                    const auto rl = rd.read_f32(mp + "attention_connection.reader.read_logit");
                    const auto wl = rd.read_f32(mp + "attention_connection.writer.write_logit");
                    const auto ret = rd.read_f32(mp + "attention_connection.writer.discount.retention_logit");
                    for (int s = 0; s < 3; ++s) {
                        mh.attn_read_logit[s] = rl[s];
                        mh.attn_write_logit[s] = wl[s];
                        mh.attn_ret_logit[s] = ret[s];
                    }
                    const auto an = rd.read_f32(mp + "attention_norm.weight");
                    mh.off_attn_norm = push_bytes(an.data(), kDim * sizeof(float));
                }

                if (bs.ffn != FfnKind::None) {
                    const auto rl = rd.read_f32(fp + "ffn_connection.reader.read_logit");
                    const auto wl = rd.read_f32(fp + "ffn_connection.writer.write_logit");
                    const auto ret = rd.read_f32(fp + "ffn_connection.writer.discount.retention_logit");
                    for (int s = 0; s < 3; ++s) {
                        mh.ffn_read_logit[s] = rl[s];
                        mh.ffn_write_logit[s] = wl[s];
                        mh.ffn_ret_logit[s] = ret[s];
                    }
                    const auto fn = rd.read_f32(fp + "ffn_norm.weight");
                    mh.off_ffn_norm = push_bytes(fn.data(), kDim * sizeof(float));
                }

                if (bs.ffn == FfnKind::Moe) {
                    const auto srl = rd.read_f32(fp + "shortcut_moe_reader.read_logit");
                    for (int s = 0; s < 3; ++s) {
                        mh.sc_read_logit[s] = srl[s];
                    }
                    const auto scn = rd.read_f32(fp + "shortcut_moe_pre_norm.weight");
                    const auto rb = rd.read_f32(fp + "router_biases");
                    const auto rn = rd.read_f32(fp + "routed_expert_norm.weight");
                    mh.off_sc_norm = push_bytes(scn.data(), kDim * sizeof(float));
                    mh.off_router_bias = push_bytes(rb.data(), kNumExperts * sizeof(float));
                    mh.off_latent_norm = push_bytes(rn.data(), kMoeLatentDim * sizeof(float));
                }

                if (bs.mixer == MixerKind::Gdp) {
                    const auto alog = rd.read_f32(mp + "attention.decay.A_log");
                    const auto dtb = rd.read_f32(mp + "attention.decay.dt_bias");
                    const auto onw = rd.read_f32(mp + "attention.o_norm.weight");
                    const auto qc = rd.read_f32(mp + "attention.q_conv1d.weight");
                    const auto kc = rd.read_f32(mp + "attention.k_conv1d.weight");
                    const auto vc = rd.read_f32(mp + "attention.v_conv1d.weight");
                    const auto wd = rd.read_bf16(mp + "attention.w_decay.weight");
                    const auto wb = rd.read_bf16(mp + "attention.w_beta.weight");

                    float alog_pad[8]{};
                    float dtb_pad[8]{};
                    std::memcpy(alog_pad, alog.data() + chip_rank * 6u, 6u * sizeof(float));
                    std::memcpy(dtb_pad, dtb.data() + chip_rank * 6u, 6u * sizeof(float));
                    mh.off_gdp_a_log = push_bytes(alog_pad, 32u);
                    mh.off_gdp_dt_bias = push_bytes(dtb_pad, 32u);
                    mh.off_gdp_o_norm = push_bytes(onw.data() + chip_rank * 384u, 384u * sizeof(float));

                    // Concatenate local chip's Q [768, 4], K [2304, 4], V [1152, 4] conv1d weights and
                    // pre-transpose each 64-ch block to [66][4 taps][64 ch] FP32 for 1-UNPACR SFPU conv1d!
                    cursor = pad64(cursor);
                    mh.off_gdp_conv_w = cursor;
                    std::vector<float> cw_cat(4224u * 4u, 0.0f);
                    std::memcpy(cw_cat.data(), qc.data() + chip_rank * 768u * 4u, 768u * 4u * sizeof(float));
                    std::memcpy(cw_cat.data() + 768u * 4u, kc.data() + chip_rank * 2304u * 4u,
                                2304u * 4u * sizeof(float));
                    std::memcpy(cw_cat.data() + (768u + 2304u) * 4u, vc.data() + chip_rank * 1152u * 4u,
                                1152u * 4u * sizeof(float));
                    std::vector<float> cw_tiled(4224u * 4u, 0.0f);
                    for (uint32_t cb = 0u; cb < 66u; ++cb) {
                        for (uint32_t j = 0u; j < 64u; ++j) {
                            for (uint32_t tap = 0u; tap < 4u; ++tap) {
                                cw_tiled[cb * 256u + tap * 64u + j] = cw_cat[(cb * 64u + j) * 4u + tap];
                            }
                        }
                    }
                    std::memcpy(meta.data() + cursor, cw_tiled.data(), cw_tiled.size() * sizeof(float));
                    cursor = pad64(cursor + uint32_t(cw_tiled.size() * sizeof(float)));

                    // Pre-tile w_decay [6, 3072] + w_beta [18, 3072] -> 2 x [192][16][16] BF16 strips.
                    std::vector<uint16_t> wdb_strips(2u * (kDim >> 4) * 256u, 0u);
                    const uint16_t *wd_chip = wd.data() + chip_rank * 6u * kDim;
                    const uint16_t *wb_chip = wb.data() + chip_rank * 18u * kDim;
                    const uint32_t k_tiles = kDim >> 4;
                    for (uint32_t row = 0u; row < 24u; ++row) {
                        const uint16_t *src_row = (row < 6u) ? (wd_chip + row * kDim) : (wb_chip + (row - 6u) * kDim);
                        const uint32_t strip = row >> 4;
                        const uint32_t lr = row & 15u;
                        uint16_t *dst_strip = wdb_strips.data() + strip * k_tiles * 256u;
                        for (uint32_t f = 0u; f < k_tiles; ++f) {
                            std::memcpy(dst_strip + f * 256u + lr * 16u, src_row + f * 16u, 16u * sizeof(uint16_t));
                        }
                    }
                    mh.off_gdp_w_decay = push_bytes(wdb_strips.data(), k_tiles * 256u * sizeof(uint16_t));
                    mh.off_gdp_w_beta =
                        push_bytes(wdb_strips.data() + k_tiles * 256u, k_tiles * 256u * sizeof(uint16_t));

                    // Upload GDP mixer dense strips: [wq(48), wk(144), wv(72), wo_gate(24)] = 288 strips
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wq.weight"), chip_rank * 48u, 48u,
                                             ld.mixer_qkv_addr, 0u, 0u);
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wk.weight"), chip_rank * 144u, 144u,
                                             ld.mixer_qkv_addr, 0u, 48u);
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wv.weight"), chip_rank * 72u, 72u,
                                             ld.mixer_qkv_addr, 0u, 192u);
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wo_gate.weight"), chip_rank * 24u,
                                             24u, ld.mixer_qkv_addr, 0u, 264u);
                    upload_col_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wo.weight"), chip_rank * 24u, 24u,
                                             ld.mixer_wo_addr, 0u);
                    if (load_prefill_weights) {
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.wq.weight"), chip_rank * 48u,
                                                   48u, ld.pf_qkv_addr, 0u);
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.wk.weight"), chip_rank * 144u,
                                                   144u, ld.pf_qkv_addr, 12u);
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.wv.weight"), chip_rank * 72u,
                                                   72u, ld.pf_qkv_addr, 48u);
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.wo_gate.weight"),
                                                   chip_rank * 24u, 24u, ld.pf_qkv_addr, 66u);
                        upload_pf_64x64_col_sliced(sess_, r, rd, rd.find(mp + "attention.wo.weight"), chip_rank * 24u,
                                                   24u, ld.pf_wo_addr);
                    }
                } else {
                    const auto qiw = rd.read_f32(mp + "attention.indexer.q_input_norm.weight");
                    const auto qib = rd.read_f32(mp + "attention.indexer.q_input_norm.bias");
                    const auto knw = rd.read_f32(mp + "attention.indexer.k_norm.weight");
                    const auto knb = rd.read_f32(mp + "attention.indexer.k_norm.bias");
                    const auto wp = rd.read_bf16(mp + "attention.indexer.weights_proj.weight");

                    mh.off_dsa_q_in_w = push_bytes(qiw.data(), kDim * sizeof(float));
                    mh.off_dsa_q_in_b = push_bytes(qib.data(), kDim * sizeof(float));
                    mh.off_dsa_k_norm_w = push_bytes(knw.data(), 128u * sizeof(float));
                    mh.off_dsa_k_norm_b = push_bytes(knb.data(), 128u * sizeof(float));
                    mh.off_dsa_w_proj = push_bytes(wp.data(), 4u * kDim * sizeof(uint16_t));

                    // Upload DSA mixer dense strips: [wq(64), wk(16 rep), wv(16 rep)] = 96 strips
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wq.weight"), chip_rank * 64u, 64u,
                                             ld.mixer_qkv_addr, 0u, 0u);
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wk.weight"), 0u, 16u,
                                             ld.mixer_qkv_addr, 0u, 64u);
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wv.weight"), 0u, 16u,
                                             ld.mixer_qkv_addr, 0u, 80u);
                    upload_col_sliced_strips(sess_, r, rd, rd.find(mp + "attention.wo.weight"), chip_rank * 64u, 64u,
                                             ld.mixer_wo_addr, 0u);
                    // Indexer projections: [wq_b(32 rep), wk(8 rep)] = 40 strips
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.indexer.wq_b.weight"), 0u, 32u,
                                             ld.dsa_idx_proj_addr, 0u, 0u);
                    upload_row_sliced_strips(sess_, r, rd, rd.find(mp + "attention.indexer.wk.weight"), 0u, 8u,
                                             ld.dsa_idx_proj_addr, 0u, 32u);
                    if (load_prefill_weights) {
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.wq.weight"), chip_rank * 64u,
                                                   64u, ld.pf_qkv_addr, 0u);
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.wk.weight"), 0u, 16u,
                                                   ld.pf_qkv_addr, 16u);
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.wv.weight"), 0u, 16u,
                                                   ld.pf_qkv_addr, 20u);
                        upload_pf_64x64_col_sliced(sess_, r, rd, rd.find(mp + "attention.wo.weight"), chip_rank * 64u,
                                                   64u, ld.pf_wo_addr);
                        const uint32_t wq_b_ch_b = uint32_t(48ull * pf_wblk_of(bf.idx));
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.indexer.wq_b.weight"), 0u, 32u,
                                                   ld.pf_idx_addr, 0u);
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(mp + "attention.indexer.wk.weight"), 0u, 8u,
                                                   ld.pf_idx_addr + wq_b_ch_b, 0u);
                    }
                }

                std::memcpy(meta.data(), &mh, sizeof(NcBlockMetaHdr));
                sess_.write_dram(r, 0u, ld.meta_dram_addr, meta.data(), meta.size());

                // 2. FFN / MoE weights
                if (bs.ffn == FfnKind::Dense) {
                    upload_row_sliced_strips(sess_, r, rd, rd.find(fp + "ffn.ffn.w1.weight"), chip_rank * 192u, 192u,
                                             ld.ffn_w1_addr, 0u);
                    upload_col_sliced_strips(sess_, r, rd, rd.find(fp + "ffn.ffn.w2.weight"), chip_rank * 192u, 192u,
                                             ld.ffn_w2_addr, 0u);
                    if (load_prefill_weights) {
                        const uint32_t s0 = pf_sp_ffn ? 0u : (chip_rank * 192u);
                        const uint32_t ns = pf_sp_ffn ? 768u : 192u;
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(fp + "ffn.ffn.w1.weight"), s0, ns,
                                                   ld.pf_ffn_w1_addr, 0u);
                        upload_pf_64x64_col_sliced(sess_, r, rd, rd.find(fp + "ffn.ffn.w2.weight"), s0, ns,
                                                   ld.pf_ffn_w2_addr);
                    }
                } else if (bs.ffn == FfnKind::Moe) {
                    upload_row_sliced_strips(sess_, r, rd, rd.find(fp + "gate.weight"), chip_rank * 8u, 8u,
                                             ld.moe_gate_addr, 0u);
                    upload_row_sliced_strips(sess_, r, rd, rd.find(fp + "routed_expert_down_proj.weight"),
                                             chip_rank * 12u, 12u, ld.moe_down_addr, 0u);
                    upload_col_sliced_strips(sess_, r, rd, rd.find(fp + "routed_expert_up_proj.weight"),
                                             chip_rank * 12u, 12u, ld.moe_up_addr, 0u);
                    upload_row_sliced_strips(sess_, r, rd, rd.find(fp + "shared_experts.w1.weight"), chip_rank * 64u,
                                             64u, ld.ffn_w1_addr, 0u);
                    upload_col_sliced_strips(sess_, r, rd, rd.find(fp + "shared_experts.w2.weight"), chip_rank * 64u,
                                             64u, ld.ffn_w2_addr, 0u);
                    if (load_prefill_weights) {
                        const uint32_t g0 = pf_sp_latent ? 0u : (chip_rank * 8u);
                        const uint32_t gn = pf_sp_latent ? 32u : 8u;
                        const uint32_t l0 = pf_sp_latent ? 0u : (chip_rank * 12u);
                        const uint32_t ln = pf_sp_latent ? 48u : 12u;
                        const uint32_t sh0 = pf_sp_ffn ? 0u : (chip_rank * 64u);
                        const uint32_t shn = pf_sp_ffn ? 256u : 64u;
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(fp + "gate.weight"), g0, gn,
                                                   ld.pf_moe_gate_addr, 0u);
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(fp + "routed_expert_down_proj.weight"), l0, ln,
                                                   ld.pf_moe_down_addr, 0u);
                        upload_pf_64x64_col_sliced(sess_, r, rd, rd.find(fp + "routed_expert_up_proj.weight"), l0, ln,
                                                   ld.pf_moe_up_addr);
                        upload_pf_64x64_row_sliced(sess_, r, rd, rd.find(fp + "shared_experts.w1.weight"), sh0, shn,
                                                   ld.pf_ffn_w1_addr, 0u);
                        upload_pf_64x64_col_sliced(sess_, r, rd, rd.find(fp + "shared_experts.w2.weight"), sh0, shn,
                                                   ld.pf_ffn_w2_addr);
                    }

                    // Routed experts: 512 experts, batch 16 experts at a time per channel for max BAR4 WC throughput!
                    constexpr uint32_t kExpBatch = 16u;
                    const uint32_t sb_w1 = strip_bytes_for_cols(768u, bf.exp_w1);
                    const uint32_t sb_w2 = strip_bytes_for_cols(1024u, bf.exp_w2);
                    const uint32_t w1_exp_ch_b = 8u * sb_w1;
                    const uint32_t w2_exp_ch_b = 6u * sb_w2;
                    std::array<std::vector<uint8_t>, 8> w1_ch, w2_ch;
                    for (int ch = 0; ch < 8; ++ch) {
                        w1_ch[ch].resize(size_t(kExpBatch) * w1_exp_ch_b);
                        w2_ch[ch].resize(size_t(kExpBatch) * w2_exp_ch_b);
                    }
                    const uint32_t full_w2_k_tiles = kMoeExpertInter >> 4; // 256
                    const uint32_t full_w2_sb = strip_bytes_for_cols(kMoeExpertInter, bf.exp_w2);

                    for (uint32_t e0 = 0u; e0 < kNumExperts; e0 += kExpBatch) {
                        for (uint32_t le = 0u; le < kExpBatch; ++le) {
                            const uint32_t e = e0 + le;
                            const uint32_t rot = e & 7u;
                            const std::string ep = fp + "experts." + std::to_string(e) + ".";
                            // w1: row-sliced [chip_rank*64 .. +64)
                            const TtqEntry &e_w1 = rd.find(ep + "w1.weight");
                            rd.read_slice(e_w1, uint64_t(chip_rank * 64u) * sb_w1, exp_raw_w1.data(),
                                          size_t(64u) * sb_w1, false);
                            for (uint32_t s = 0u; s < 64u; ++s) {
                                const uint32_t ch = (s + rot) & 7u;
                                const uint32_t slot = s >> 3;
                                std::memcpy(w1_ch[ch].data() + size_t(le) * w1_exp_ch_b + size_t(slot) * sb_w1,
                                            exp_raw_w1.data() + size_t(s) * sb_w1, sb_w1);
                            }
                            // w2: col-sliced [chip_rank*64 .. +64) K-tiles across 48 strips
                            const TtqEntry &e_w2 = rd.find(ep + "w2.weight");
                            rd.read_tensor(e_w2, exp_raw_w2.data(), false);
                            for (uint32_t s = 0u; s < 48u; ++s) {
                                slice_chunked_strip(exp_raw_w2.data() + size_t(s) * full_w2_sb, full_w2_k_tiles,
                                                    bf.exp_w2, chip_rank * 64u, 64u, exp_slice_tmp.data());
                                const uint32_t ch = (s + rot) & 7u;
                                const uint32_t slot = s >> 3;
                                std::memcpy(w2_ch[ch].data() + size_t(le) * w2_exp_ch_b + size_t(slot) * sb_w2,
                                            exp_slice_tmp.data(), sb_w2);
                            }
                        }
                        for (uint32_t ch = 0u; ch < 8u; ++ch) {
                            sess_.write_dram(r, ch, uint64_t(ld.moe_exp_w1_addr) + uint64_t(e0) * w1_exp_ch_b,
                                             w1_ch[ch].data(), w1_ch[ch].size());
                            sess_.write_dram(r, ch, uint64_t(ld.moe_exp_w2_addr) + uint64_t(e0) * w2_exp_ch_b,
                                             w2_ch[ch].data(), w2_ch[ch].size());
                        }
                    }
                }
            }

            // Optional along-K BFP4 draft LM head (output.weight: 4096 strips/chip = 108 MiB/chip)
            if (draft_lmh_rd != nullptr) {
                upload_row_sliced_strips(sess_, r, *draft_lmh_rd, draft_lmh_rd->find("output.weight"),
                                         chip_rank * 4096u, 4096u, base_cfg_.draft_lm_head_addr, 0u);
            }

            // Stage 3 MTP Drafter weights (mtp_linear + mtp_layers.0: DSA + Shortcut MoE 512 experts)
            if (mtp_rd != nullptr) {
                const auto &mrd = *mtp_rd;
                const NcLayerDesc &mld = layers_[NC_MTP_LAYER_IDX];
                const auto mtp_exp_fmt = TtqFormat(mrd.header().expert_fmt);
                const uint32_t ms768_e = strip_bytes_for_cols(768u, mtp_exp_fmt);
                const uint32_t ms1024_e = strip_bytes_for_cols(1024u, mtp_exp_fmt);
                const uint64_t mtp_pf_wblk = (mld.wfmt_dense == NC_WFMT_BFP4) ? 2304ull : 4352ull;

                // 1. Packed metadata blob for MTP block 40
                std::vector<uint8_t> meta(meta_sizes[NC_MTP_LAYER_IDX], 0u);
                NcBlockMetaHdr mh{};
                uint32_t cursor = pad64(sizeof(NcBlockMetaHdr));
                auto push_bytes = [&](const void *src, uint32_t n) -> uint32_t {
                    cursor = pad64(cursor);
                    const uint32_t off = cursor;
                    std::memcpy(meta.data() + off, src, n);
                    cursor = pad64(cursor + n);
                    return off;
                };
                const auto m_ne = mrd.read_f32("mtp_norm_e.weight");
                const auto m_nh = mrd.read_f32("mtp_norm_h.weight");
                const auto m_nf = mrd.read_f32("mtp_norm.weight");
                const auto m_an = mrd.read_f32("mtp_layers.0.attention_norm.weight");
                const auto m_fn = mrd.read_f32("mtp_layers.0.ffn_norm.weight");
                const auto m_sn = mrd.read_f32("mtp_layers.0.shortcut_moe_pre_norm.weight");
                const auto m_rb = mrd.read_f32("mtp_layers.0.router_biases");
                const auto m_rn = mrd.read_f32("mtp_layers.0.routed_expert_norm.weight");
                const auto m_qiw = mrd.read_f32("mtp_layers.0.attention.indexer.q_input_norm.weight");
                const auto m_qib = mrd.read_f32("mtp_layers.0.attention.indexer.q_input_norm.bias");
                const auto m_knw = mrd.read_f32("mtp_layers.0.attention.indexer.k_norm.weight");
                const auto m_knb = mrd.read_f32("mtp_layers.0.attention.indexer.k_norm.bias");
                const auto m_wp = mrd.read_bf16("mtp_layers.0.attention.indexer.weights_proj.weight");

                mh.off_mtp_norm_e = push_bytes(m_ne.data(), kDim * sizeof(float));
                mh.off_mtp_norm_h = push_bytes(m_nh.data(), kDim * sizeof(float));
                mh.off_mtp_norm = push_bytes(m_nf.data(), kDim * sizeof(float));
                mh.off_attn_norm = push_bytes(m_an.data(), kDim * sizeof(float));
                mh.off_ffn_norm = push_bytes(m_fn.data(), kDim * sizeof(float));
                mh.off_sc_norm = push_bytes(m_sn.data(), kDim * sizeof(float));
                mh.off_router_bias = push_bytes(m_rb.data(), kNumExperts * sizeof(float));
                mh.off_latent_norm = push_bytes(m_rn.data(), kMoeLatentDim * sizeof(float));
                mh.off_dsa_q_in_w = push_bytes(m_qiw.data(), kDim * sizeof(float));
                mh.off_dsa_q_in_b = push_bytes(m_qib.data(), kDim * sizeof(float));
                mh.off_dsa_k_norm_w = push_bytes(m_knw.data(), 128u * sizeof(float));
                mh.off_dsa_k_norm_b = push_bytes(m_knb.data(), 128u * sizeof(float));
                mh.off_dsa_w_proj = push_bytes(m_wp.data(), 4u * kDim * sizeof(uint16_t));
                std::memcpy(meta.data(), &mh, sizeof(NcBlockMetaHdr));
                sess_.write_dram(r, 0u, mld.meta_dram_addr, meta.data(), meta.size());

                // 2. mtp_linear [3072, 6144] RowParallel (chip_rank * 96 K-tiles -> 1,536 cols/chip)
                upload_col_sliced_strips(sess_, r, mrd, mrd.find("mtp_linear.weight"), chip_rank * 96u, 96u,
                                         base_cfg_.mtp_linear_addr, 0u);
                if (load_prefill_weights) {
                    upload_pf_64x64_col_sliced(sess_, r, mrd, mrd.find("mtp_linear.weight"), chip_rank * 96u, 96u,
                                               base_cfg_.pf_mtp_linear_addr);
                }

                // 3. mtp_layers.0 DSA mixer weights
                const std::string mp = "mtp_layers.0.";
                upload_row_sliced_strips(sess_, r, mrd, mrd.find(mp + "attention.wq.weight"), chip_rank * 64u, 64u,
                                         mld.mixer_qkv_addr, 0u, 0u);
                upload_row_sliced_strips(sess_, r, mrd, mrd.find(mp + "attention.wk.weight"), 0u, 16u,
                                         mld.mixer_qkv_addr, 0u, 64u);
                upload_row_sliced_strips(sess_, r, mrd, mrd.find(mp + "attention.wv.weight"), 0u, 16u,
                                         mld.mixer_qkv_addr, 0u, 80u);
                upload_col_sliced_strips(sess_, r, mrd, mrd.find(mp + "attention.wo.weight"), chip_rank * 64u, 64u,
                                         mld.mixer_wo_addr, 0u);
                upload_row_sliced_strips(sess_, r, mrd, mrd.find(mp + "attention.indexer.wq_b.weight"), 0u, 32u,
                                         mld.dsa_idx_proj_addr, 0u, 0u);
                upload_row_sliced_strips(sess_, r, mrd, mrd.find(mp + "attention.indexer.wk.weight"), 0u, 8u,
                                         mld.dsa_idx_proj_addr, 0u, 32u);
                if (load_prefill_weights) {
                    upload_pf_64x64_row_sliced(sess_, r, mrd, mrd.find(mp + "attention.wq.weight"), chip_rank * 64u, 64u,
                                               mld.pf_qkv_addr, 0u);
                    upload_pf_64x64_row_sliced(sess_, r, mrd, mrd.find(mp + "attention.wk.weight"), 0u, 16u,
                                               mld.pf_qkv_addr, 16u);
                    upload_pf_64x64_row_sliced(sess_, r, mrd, mrd.find(mp + "attention.wv.weight"), 0u, 16u,
                                               mld.pf_qkv_addr, 20u);
                    upload_pf_64x64_col_sliced(sess_, r, mrd, mrd.find(mp + "attention.wo.weight"), chip_rank * 64u, 64u,
                                               mld.pf_wo_addr);
                    const uint32_t wq_b_ch_b = uint32_t(48ull * mtp_pf_wblk);
                    upload_pf_64x64_row_sliced(sess_, r, mrd, mrd.find(mp + "attention.indexer.wq_b.weight"), 0u, 32u,
                                               mld.pf_idx_addr, 0u);
                    upload_pf_64x64_row_sliced(sess_, r, mrd, mrd.find(mp + "attention.indexer.wk.weight"), 0u, 8u,
                                               mld.pf_idx_addr + wq_b_ch_b, 0u);
                }

                // 4. mtp_layers.0 Shortcut MoE dense + 512 routed experts
                const std::string fp = "mtp_layers.0.";
                upload_row_sliced_strips(sess_, r, mrd, mrd.find(fp + "gate.weight"), chip_rank * 8u, 8u,
                                         mld.moe_gate_addr, 0u);
                upload_row_sliced_strips(sess_, r, mrd, mrd.find(fp + "routed_expert_down_proj.weight"),
                                         chip_rank * 12u, 12u, mld.moe_down_addr, 0u);
                upload_col_sliced_strips(sess_, r, mrd, mrd.find(fp + "routed_expert_up_proj.weight"), chip_rank * 12u,
                                         12u, mld.moe_up_addr, 0u);
                upload_row_sliced_strips(sess_, r, mrd, mrd.find(fp + "shared_experts.w1.weight"), chip_rank * 64u, 64u,
                                         mld.ffn_w1_addr, 0u);
                upload_col_sliced_strips(sess_, r, mrd, mrd.find(fp + "shared_experts.w2.weight"), chip_rank * 64u, 64u,
                                         mld.ffn_w2_addr, 0u);
                if (load_prefill_weights) {
                    upload_pf_64x64_row_sliced(sess_, r, mrd, mrd.find(fp + "gate.weight"), chip_rank * 8u, 8u,
                                               mld.pf_moe_gate_addr, 0u);
                    upload_pf_64x64_row_sliced(sess_, r, mrd, mrd.find(fp + "routed_expert_down_proj.weight"),
                                               chip_rank * 12u, 12u, mld.pf_moe_down_addr, 0u);
                    upload_pf_64x64_col_sliced(sess_, r, mrd, mrd.find(fp + "routed_expert_up_proj.weight"),
                                               chip_rank * 12u, 12u, mld.pf_moe_up_addr);
                    upload_pf_64x64_row_sliced(sess_, r, mrd, mrd.find(fp + "shared_experts.w1.weight"), chip_rank * 64u,
                                               64u, mld.pf_ffn_w1_addr, 0u);
                    upload_pf_64x64_col_sliced(sess_, r, mrd, mrd.find(fp + "shared_experts.w2.weight"), chip_rank * 64u,
                                               64u, mld.pf_ffn_w2_addr);
                }

                constexpr uint32_t kExpBatch = 16u;
                const uint32_t w1_exp_ch_b = 8u * ms768_e;
                const uint32_t w2_exp_ch_b = 6u * ms1024_e;
                std::array<std::vector<uint8_t>, 8> w1_ch, w2_ch;
                for (int ch = 0; ch < 8; ++ch) {
                    w1_ch[ch].resize(size_t(kExpBatch) * w1_exp_ch_b);
                    w2_ch[ch].resize(size_t(kExpBatch) * w2_exp_ch_b);
                }
                const uint32_t full_w2_k_tiles = kMoeExpertInter >> 4;
                const uint32_t full_w2_sb = strip_bytes_for_cols(kMoeExpertInter, mtp_exp_fmt);
                std::vector<uint8_t> m_raw_w1(size_t(64u) * ms768_e);
                std::vector<uint8_t> m_raw_w2(size_t(48u) * full_w2_sb);
                std::vector<uint8_t> m_slice_tmp(ms1024_e);

                for (uint32_t e0 = 0u; e0 < kNumExperts; e0 += kExpBatch) {
                    for (uint32_t le = 0u; le < kExpBatch; ++le) {
                        const uint32_t e = e0 + le;
                        const uint32_t rot = e & 7u;
                        const std::string ep = fp + "experts." + std::to_string(e) + ".";
                        const TtqEntry &e_w1 = mrd.find(ep + "w1.weight");
                        mrd.read_slice(e_w1, uint64_t(chip_rank * 64u) * ms768_e, m_raw_w1.data(),
                                       size_t(64u) * ms768_e, false);
                        for (uint32_t s = 0u; s < 64u; ++s) {
                            const uint32_t ch = (s + rot) & 7u;
                            const uint32_t slot = s >> 3;
                            std::memcpy(w1_ch[ch].data() + size_t(le) * w1_exp_ch_b + size_t(slot) * ms768_e,
                                        m_raw_w1.data() + size_t(s) * ms768_e, ms768_e);
                        }
                        const TtqEntry &e_w2 = mrd.find(ep + "w2.weight");
                        mrd.read_tensor(e_w2, m_raw_w2.data(), false);
                        for (uint32_t s = 0u; s < 48u; ++s) {
                            slice_chunked_strip(m_raw_w2.data() + size_t(s) * full_w2_sb, full_w2_k_tiles, mtp_exp_fmt,
                                                chip_rank * 64u, 64u, m_slice_tmp.data());
                            const uint32_t ch = (s + rot) & 7u;
                            const uint32_t slot = s >> 3;
                            std::memcpy(w2_ch[ch].data() + size_t(le) * w2_exp_ch_b + size_t(slot) * ms1024_e,
                                        m_slice_tmp.data(), ms1024_e);
                        }
                    }
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        sess_.write_dram(r, ch, uint64_t(mld.moe_exp_w1_addr) + uint64_t(e0) * w1_exp_ch_b,
                                         w1_ch[ch].data(), w1_ch[ch].size());
                        sess_.write_dram(r, ch, uint64_t(mld.moe_exp_w2_addr) + uint64_t(e0) * w2_exp_ch_b,
                                         w2_ch[ch].data(), w2_ch[ch].size());
                    }
                }
            }
            // --- S6_VISION ---
            if (vis_rd != nullptr) {
                upload_vision_chip(r, *vis_rd);
            }
            // --- /S6_VISION ---
        } catch (const std::exception &ex) {
            if (err_flag.exchange(1) == 0) {
                err_msg = "Chip " + std::to_string(r) + " upload failed: " + ex.what();
            }
        }
    };

    std::vector<std::thread> threads;
    for (size_t r = 0; r < sess_.num_chips(); ++r) {
        threads.emplace_back(upload_chip, r);
    }
    for (auto &t : threads) {
        t.join();
    }
    if (err_flag.load() != 0) {
        throw std::runtime_error(err_msg);
    }
}

void NcRuntime::boot_trampoline_and_decode() {
    const size_t chips = sess_.num_chips();
    const bool is_sil = sess_.is_silicon();

    // 12-byte BRISC boot stub at 0x00000 jumping straight to resident nc_tramp (0x17F000):
    //   lui  t0, 0x17f     (0x0017f2b7)
    //   jalr x0, 0(t0)     (0x00028067)
    //   nop                (0x00000013)
    static constexpr uint32_t kBootStub[3] = {0x0017F2B7u, 0x00028067u, 0x00000013u};

    sess_.hold_all_brisc();

    uint32_t lead_coords[4]{};
    std::vector<uint8_t> eth_zeros(0x100u, 0u);
    for (size_t r = 0; r < chips; ++r) {
        const TtQb2ChipGrid &g = sess_.grid(r);
        const uint32_t root = g.coords[0];
        lead_coords[r] = root;
        const uint32_t y0 = g.rows.front();
        const uint32_t y1 = g.rows.back();

        // Multicast shared layer table + zero initial ETH_DONE/ETH_TRIG + resident nc_tramp binary to all cores!
        sess_.multicast_l1(r, NC_DEC_LAYERS_ADDR, layers_.data(), sizeof(layers_));
        sess_.multicast_l1(r, NC_DEC_ETH_DONE_ADDR, eth_zeros.data(), eth_zeros.size());
        sess_.multicast_l1(r, NC_TRAMP_BASE, kNcTrampBin, sizeof(kNcTrampBin));

        for (size_t ti = 0; ti < g.coords.size(); ++ti) {
            const uint32_t coord = g.coords[ti];
            const uint32_t bank = uint32_t(ti) & 7u;

            NcDecCfg cfg = base_cfg_;
            cfg.chip_rank = uint32_t(r);
            cfg.num_chips = uint32_t(chips);
            cfg.core_rank = uint32_t(ti);
            cfg.num_cores = uint32_t(g.coords.size());
            cfg.my_coord = coord;
            cfg.lead_coord = root;
            cfg.lead_noc1_coord = root;
            cfg.is_silicon = is_sil ? 1u : 0u;
            cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
            for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
                cfg.rects[ri][0] = g.col_runs[ri].first;
                cfg.rects[ri][1] = y0;
                cfg.rects[ri][2] = g.col_runs[ri].second;
                cfg.rects[ri][3] = y1;
            }
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, coord >> 6);
                cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
            }
            for (uint32_t lane = 0u; lane < 4u; ++lane) {
                cfg.eth_noc1[lane] = g.eth_coords[lane];
            }
            for (size_t cj = 0; cj < g.coords.size() && cj < NC_MAX_CORES; ++cj) {
                cfg.all_coords[cj] = g.coords[cj];
            }
            cfg.grid_rows = uint32_t(g.rows.size());
            cfg.grid_cols = uint32_t(g.cols.size());
            cfg.grid_row = uint32_t(ti) / cfg.grid_cols;
            cfg.grid_col = uint32_t(ti) % cfg.grid_cols;
            for (uint32_t ci = 0u; ci < cfg.grid_cols && ci < 14u; ++ci) {
                cfg.col_x[ci] = uint16_t(g.cols[ci]);
            }
            for (uint32_t ri = 0u; ri < cfg.grid_rows && ri < 10u; ++ri) {
                cfg.row_y[ri] = uint16_t(g.rows[ri]);
            }
            if ((uint32_t(cfg.col_x[cfg.grid_col]) | (uint32_t(cfg.row_y[cfg.grid_row]) << 6)) != coord) {
                throw std::runtime_error("Grid coord ordering mismatch in boot_trampoline_and_decode");
            }

            NcTrampMailbox mb{};
            mb.magic = NC_TRAMP_MAGIC;
            mb.chip = uint32_t(r);
            mb.tile_index = uint32_t(ti);
            mb.chip_tiles = uint32_t(g.coords.size());
            mb.my_coord = coord;
            mb.root_coord = root;
            mb.dram_coord = TtQb2Session::dram_noc0_coord(bank, coord >> 6);
            mb.dram_noc1 = TtQb2Session::dram_noc1_coord(bank);
            mb.dram_bank = bank;
            mb.sim = is_sil ? 0u : 1u;
            mb.num_rects = cfg.num_rects;
            for (uint32_t ri = 0u; ri < mb.num_rects; ++ri) {
                const uint32_t x0 = g.col_runs[ri].first;
                const uint32_t x1 = g.col_runs[ri].second;
                mb.grid_rects[ri] = (x0 << 12) | (y0 << 18) | x1 | (y1 << 6);
            }

            sess_.write_l1(r, coord, NC_DEC_CFG_ADDR, &cfg, sizeof(cfg));
            sess_.write_l1(r, coord, NC_TRAMP_MAILBOX_ADDR, &mb, sizeof(mb));
            sess_.write_l1(r, coord, 0x00000u, kBootStub, sizeof(kBootStub));
        }
    }

    // Boot resident ERISC1 ring-AG on all 4 chips BEFORE releasing Tensix BRISCs!
    sess_.boot_erisc1(lead_coords, NC_DEC_ETH_DONE_ADDR);
    sess_.release_all_brisc();

    // Wait for nc_tramp initial boot handshake across all 4 chips
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (sess_.read_l1_u32(r, root, NC_TRAMP_MAILBOX_ADDR + uint32_t(offsetof(NcTrampMailbox, booted))) !=
               NC_TRAMP_MAGIC) {
            if (is_sil) {
                if (std::chrono::steady_clock::now() >= dl) {
                    throw std::runtime_error("nc_tramp boot timed out on chip " + std::to_string(r));
                }
                usleep(50);
            } else {
                sess_.sim_clock(5000);
            }
        }
    }

    // Trigger nc_tramp to load overlay_decode (BRISC + 4 workers) from DRAM and enter brisc_nc_dec!
    tramp_seq_ = 0u;
    dec_cmd_seq_ = 0u;
    const double switch_us = switch_overlay(NcActiveOverlay::Decode);
    std::printf("[nc_runtime] Resident ERISC1 + nc_tramp + overlay_decode booted across 4x%zu=%zu cores (tramp %.1f us)\n",
                sess_.grid(0).coords.size(), 4u * sess_.grid(0).coords.size(), switch_us);
}

double NcRuntime::switch_overlay(NcActiveOverlay target) {
    if (target == active_ovl_) {
        return 0.0;
    }
    const size_t chips = sess_.num_chips();
    const bool is_sil = sess_.is_silicon();
    const auto t0 = std::chrono::steady_clock::now();

    // If currently inside a running overlay, gracefully yield back into resident nc_tramp (0x17F008)!
    double pure_us = 0.0;
    if (active_ovl_ == NcActiveOverlay::Decode || active_ovl_ == NcActiveOverlay::DecodeB1 ||
        active_ovl_ == NcActiveOverlay::Prefill || active_ovl_ == NcActiveOverlay::Vision) {
        const auto ty0 = std::chrono::steady_clock::now();
        const uint32_t seq = ++dec_cmd_seq_;
        NcDecCmd cmd{};
        cmd.go = seq;
        cmd.op = NC_OP_TRAMPOLINE;
        for (size_t r = 0; r < chips; ++r) {
            const uint32_t root = sess_.grid(r).coords[0];
            sess_.write_l1(r, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                           sizeof(cmd) - 4u);
            sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
        }
        poll_decode_done(seq, 5000u);
        pure_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ty0).count();
    }

    // Hard Law #7: split P300 clock caps strictly between overlay_prefill (850 MHz locked until Stage 7B)
    // and overlay_vision (Stage 7A certified MHz, overridable via TT_LAB_VISION_FMAX_MHZ); restore 1,350 MHz on decode!
    if (is_sil) {
        if (target == NcActiveOverlay::Prefill) {
            uint32_t cap = prefill_fmax_mhz_;
            const char *env_cap = std::getenv("TT_LAB_FORCE_FMAX_MHZ");
            const bool forced = (env_cap != nullptr && env_cap[0] != '\0');
            if (forced) {
                cap = uint32_t(std::strtoul(env_cap, nullptr, 10));
            }
            if (sess_.is_p300_card() || forced || cap < 1350u) {
                sess_.apply_dvfs(cap, true);
            } else {
                sess_.apply_dvfs(1350u, true);
            }
        } else if (target == NcActiveOverlay::Vision) {
            uint32_t cap = vision_fmax_mhz_;
            const char *env_vcap = std::getenv("TT_LAB_VISION_FMAX_MHZ");
            const char *env_cap = std::getenv("TT_LAB_FORCE_FMAX_MHZ");
            const bool forced =
                (env_vcap != nullptr && env_vcap[0] != '\0') || (env_cap != nullptr && env_cap[0] != '\0');
            if (env_vcap != nullptr && env_vcap[0] != '\0') {
                cap = uint32_t(std::strtoul(env_vcap, nullptr, 10));
            } else if (env_cap != nullptr && env_cap[0] != '\0') {
                cap = uint32_t(std::strtoul(env_cap, nullptr, 10));
            }
            if (sess_.is_p300_card() || forced) {
                sess_.apply_dvfs(cap, true);
            } else {
                sess_.apply_dvfs(1350u, true);
            }
        } else if (target == NcActiveOverlay::Decode || target == NcActiveOverlay::DecodeB1) {
            // Let the trailing INA228 window + ARC board_power PI integrator decay after a high-FPU
            // Prefill/Vision burst before releasing HOST_FMAX (prevents 1 ms board_power arbiter ticks
            // across back-to-back Vision->Prefill->Decode transitions on FW 19.17).
            if (active_ovl_ == NcActiveOverlay::Prefill || active_ovl_ == NcActiveOverlay::Vision) {
                usleep(10000);
            }
            sess_.apply_dvfs(1350u, true);
        }
    }

    const auto tr0 = std::chrono::steady_clock::now();
    uint32_t bundle_addr = 0u;
    uint32_t ovl_id = NC_TRAMP_OVL_IDLE;
    switch (target) {
        case NcActiveOverlay::Decode:
            bundle_addr = tramp_dec_bundle_addr_;
            ovl_id = NC_TRAMP_OVL_DECODE;
            break;
        case NcActiveOverlay::Prefill:
            bundle_addr = tramp_pf_bundle_addr_;
            ovl_id = NC_TRAMP_OVL_PREFILL;
            break;
        case NcActiveOverlay::Vision:
            bundle_addr = tramp_vis_bundle_addr_;
            ovl_id = NC_TRAMP_OVL_VISION;
            break;
        case NcActiveOverlay::DecodeB1:
            bundle_addr = tramp_dec_b1_bundle_addr_;
            ovl_id = NC_TRAMP_OVL_DECODE_B1;
            break;
        default:
            throw std::runtime_error("switch_overlay: invalid target overlay " + std::to_string(uint32_t(target)));
    }
    const uint32_t seq = ++tramp_seq_;
    cached_dec_aiclk_mhz_ = 0u;
    const NcTrampCmd tcmd{bundle_addr, ovl_id, 0u, seq};
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_TRAMP_MAILBOX_ADDR + uint32_t(offsetof(NcTrampMailbox, cmd)), &tcmd, sizeof(tcmd));
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (sess_.read_l1_u32(r, root, NC_TRAMP_MAILBOX_ADDR + uint32_t(offsetof(NcTrampMailbox, ack_seq))) != seq) {
            if (is_sil) {
                if (std::chrono::steady_clock::now() >= dl) {
                    throw std::runtime_error("nc_tramp switch timed out on chip " + std::to_string(r));
                }
                usleep(20);
            } else {
                sess_.sim_clock(5000);
            }
        }
    }
    // Wait for target overlay's boot_workers() + sync_chip() handshake so zero race with first command!
    if (target == NcActiveOverlay::Decode || target == NcActiveOverlay::DecodeB1) {
        poll_decode_done(0xB007DEC0u, 5000u);
    } else if (target == NcActiveOverlay::Prefill) {
        poll_decode_done(0xB0079F00u, 5000u);
    // --- S6_VISION ---
    } else if (target == NcActiveOverlay::Vision) {
        poll_decode_done(NC_VIS_BOOT_MAGIC, 5000u);
    // --- /S6_VISION ---
    }
    pure_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tr0).count();
    last_pure_tramp_us_ = pure_us;

    active_ovl_ = target;
    dec_cmd_seq_ = 0u;
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

static constexpr uint32_t kDecCmdBodyOff = uint32_t(offsetof(NcDecCmd, op));
static constexpr uint32_t kDecCmdBodyBytes = uint32_t(sizeof(NcDecCmd) - offsetof(NcDecCmd, op));
static constexpr uint32_t kDecCmdCyclesOff = uint32_t(offsetof(NcDecCmd, cycles));
static_assert(kDecCmdBodyOff == 8u, "NcDecCmd::op must be 8-byte aligned for 64-bit BAR0 writes");
static_assert((kDecCmdBodyBytes % 8u) == 0u && kDecCmdBodyBytes >= 64u, "NcDecCmd body must be 8-byte multiple");
static_assert(offsetof(NcDecCmd, eth_cycles) == kDecCmdCyclesOff + 4u &&
                  offsetof(NcDecCmd, stage_cycles) == kDecCmdCyclesOff + 8u,
              "NcDecCmd timing fields must be contiguous 6 x uint32_t");

void NcRuntime::poll_decode_done(uint32_t expected_seq, uint32_t timeout_ms) {
    const size_t chips = sess_.num_chips();
    const bool is_sil = sess_.is_silicon();
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        uint32_t spins = 0u;
        while (sess_.read_l1_u32(r, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != expected_seq) {
            if (is_sil) {
                if ((++spins & 255u) == 0u && std::chrono::steady_clock::now() >= dl) {
                    const uint32_t cur_done =
                        sess_.read_l1_u32(r, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done)));
                    std::fprintf(stderr, "\n[poll_decode_done TIMEOUT] want seq=%u (op=%u)\n", expected_seq,
                                 sess_.read_l1_u32(r, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, op))));
                    for (size_t rc = 0; rc < chips; ++rc) {
                        const auto &gc = sess_.grid(rc);
                        const uint32_t rt = gc.coords[0];
                        const uint32_t d = sess_.read_l1_u32(rc, rt, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done)));
                        const uint32_t go0 = sess_.read_l1_u32(rc, rt, NC_DEC_SYNC_GO_ADDR);
                        const uint32_t arr0 = sess_.read_l1_u32(rc, rt, NC_DEC_SYNC_ARR_ADDR);
                        const uint32_t mb_cmd = sess_.read_l1_u32(rc, rt, NC_DEC_MB_ADDR + 0u);
                        const uint32_t mb_go = sess_.read_l1_u32(rc, rt, NC_DEC_MB_ADDR + 4u);
                        const uint32_t d1 = sess_.read_l1_u32(rc, rt, NC_DEC_MB_ADDR + 16u);
                        const uint32_t d2 = sess_.read_l1_u32(rc, rt, NC_DEC_MB_ADDR + 20u);
                        const uint32_t d3 = sess_.read_l1_u32(rc, rt, NC_DEC_MB_ADDR + 24u);
                        const uint32_t d4 = sess_.read_l1_u32(rc, rt, NC_DEC_MB_ADDR + 28u);
                        const uint32_t f0 = sess_.read_l1_u32(rc, rt, NC_DEC_SCALAR_ADDR + 0x700u);
                        const uint32_t f1 = sess_.read_l1_u32(rc, rt, NC_DEC_SCALAR_ADDR + 0x710u);
                        const uint32_t f2 = sess_.read_l1_u32(rc, rt, NC_DEC_SCALAR_ADDR + 0x720u);
                        const uint32_t f3 = sess_.read_l1_u32(rc, rt, NC_DEC_SCALAR_ADDR + 0x730u);
                        const uint32_t f4 = sess_.read_l1_u32(rc, rt, NC_DEC_SCALAR_ADDR + 0x740u);
                        const uint32_t f5 = sess_.read_l1_u32(rc, rt, NC_DEC_SCALAR_ADDR + 0x750u);
                        std::fprintf(stderr,
                                     "  chip %zu: done=0x%x go0=%u arr0=%u (mod%zu=%u) mb=(cmd=%u go=%u d=%u,%u,%u,%u) "
                                     "fl=[%u,%u,%u,%u,%u,%u]\n",
                                     rc, d, go0, arr0, gc.coords.size() - 1u,
                                     arr0 % uint32_t(gc.coords.size() - 1u), mb_cmd, mb_go, d1, d2, d3, d4, f0, f1, f2,
                                     f3, f4, f5);
                        if (rc == r) {
                            const uint32_t probe[] = {1u, 2u, 3u, 6u, 100u, 119u};
                            for (uint32_t p : probe) {
                                if (p < gc.coords.size()) {
                                    const uint32_t pc = gc.coords[p];
                                    const uint32_t pgo = sess_.read_l1_u32(rc, pc, NC_DEC_SYNC_GO_ADDR);
                                    const uint32_t pcmd = sess_.read_l1_u32(rc, pc, NC_DEC_MB_ADDR + 0u);
                                    const uint32_t pmgo = sess_.read_l1_u32(rc, pc, NC_DEC_MB_ADDR + 4u);
                                    const uint32_t pd1 = sess_.read_l1_u32(rc, pc, NC_DEC_MB_ADDR + 16u);
                                    const uint32_t pd2 = sess_.read_l1_u32(rc, pc, NC_DEC_MB_ADDR + 20u);
                                    const uint32_t pd3 = sess_.read_l1_u32(rc, pc, NC_DEC_MB_ADDR + 24u);
                                    const uint32_t pd4 = sess_.read_l1_u32(rc, pc, NC_DEC_MB_ADDR + 28u);
                                    const uint32_t pf0 = sess_.read_l1_u32(rc, pc, NC_DEC_SCALAR_ADDR + 0x700u);
                                    const uint32_t pf1 = sess_.read_l1_u32(rc, pc, NC_DEC_SCALAR_ADDR + 0x710u);
                                    const uint32_t pf2 = sess_.read_l1_u32(rc, pc, NC_DEC_SCALAR_ADDR + 0x720u);
                                    const uint32_t pf3 = sess_.read_l1_u32(rc, pc, NC_DEC_SCALAR_ADDR + 0x730u);
                                    const uint32_t pf4 = sess_.read_l1_u32(rc, pc, NC_DEC_SCALAR_ADDR + 0x740u);
                                    const uint32_t pf5 = sess_.read_l1_u32(rc, pc, NC_DEC_SCALAR_ADDR + 0x750u);
                                    std::fprintf(stderr,
                                                 "    core %u: go=%u mb=(cmd=%u go=%u d=%u,%u,%u,%u) fl=[%u,%u,%u,%u,%u,%u]\n",
                                                 p, pgo, pcmd, pmgo, pd1, pd2, pd3, pd4, pf0, pf1, pf2, pf3, pf4, pf5);
                                }
                            }
                        }
                    }
                    std::fflush(stderr);
                    throw std::runtime_error("overlay_decode timed out on chip " + std::to_string(r) + " (want seq " +
                                             std::to_string(expected_seq) + ", got " + std::to_string(cur_done) + ")");
                }
#if defined(__x86_64__) || defined(__i386__)
                __asm__ volatile("pause" ::: "memory");
#endif
            } else {
                sess_.sim_clock(20000);
            }
        }
    }
}

void NcRuntime::reset_slot(uint32_t slot) {
    if (slot >= NC_MAX_BATCH) {
        throw std::runtime_error("reset_slot: slot out of range");
    }
    const std::vector<uint8_t> z_ssm(12u * 2048u, 0u);
    const std::vector<uint8_t> z_conv_ch(9u * 512u, 0u);
    const std::vector<uint8_t> z_tail(20480u, 0u);
    for (size_t r = 0; r < sess_.num_chips(); ++r) {
        for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
            const NcLayerDesc &ld = layers_[bi];
            if (blocks_[bi].mixer == MixerKind::Gdp) {
                for (uint32_t ring = 0u; ring < 5u; ++ring) {
                    const uint32_t pslot = ring * NC_MAX_BATCH + slot;
                    for (uint32_t ch = 0u; ch < 8u; ++ch) {
                        sess_.write_dram(r, ch, ld.state_primary_addr + pslot * ld.state_primary_stride, z_ssm.data(),
                                         z_ssm.size());
                        sess_.write_dram(r, ch, ld.state_aux_addr + pslot * ld.state_aux_stride, z_conv_ch.data(),
                                         z_conv_ch.size());
                    }
                }
            } else {
                for (uint32_t t = 0u; t < 3u; ++t) {
                    const uint32_t tslot = t * NC_MAX_BATCH + slot;
                    sess_.write_dram(r, 0u, ld.state_aux_addr + tslot * ld.state_aux_stride, z_tail.data(),
                                     z_tail.size());
                }
            }
        }
        // Also zero 9th DSA KV layer (MTP layer 8) live + stage0 + stage1 tails!
        const NcLayerDesc &mld = layers_[NC_MTP_LAYER_IDX];
        if (mld.state_aux_addr != 0u) {
            for (uint32_t t = 0u; t < 3u; ++t) {
                const uint32_t tslot = t * NC_MAX_BATCH + slot;
                sess_.write_dram(r, 0u, mld.state_aux_addr + tslot * mld.state_aux_stride, z_tail.data(), z_tail.size());
            }
        }
    }
}

void NcRuntime::configure_page_table_for_batch(uint32_t batch_size) {
    const uint32_t eff_b = std::clamp<uint32_t>(batch_size, 1u, NC_MAX_BATCH);
    const uint32_t max_pages = base_cfg_.max_pages_per_user;
    const uint32_t pps = max_pages / eff_b;
    active_batch_pages_ = pps;
    std::vector<uint32_t> pt(size_t(NC_MAX_BATCH) * max_pages, 0u);
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        slot_page_base_[u] = (u < eff_b) ? (u * pps) : 0u;
        if (u < eff_b) {
            for (uint32_t p = 0u; p < pps; ++p) {
                pt[size_t(u) * max_pages + p] = u * pps + p;
            }
        }
    }
    for (size_t r = 0; r < sess_.num_chips(); ++r) {
        sess_.write_dram(r, 0u, base_cfg_.page_table_addr, pt.data(), pt.size() * sizeof(uint32_t));
    }
}

uint32_t NcRuntime::stitch_slot0_prepend_pages(const std::vector<uint32_t> &extra_pages) {
    const uint32_t max_pages = base_cfg_.max_pages_per_user;
    std::vector<uint32_t> pt(size_t(NC_MAX_BATCH) * max_pages, 0u);
    uint32_t dst = 0u;
    for (size_t i = 0u; i < extra_pages.size(); ++i) {
        const uint32_t src_slot = uint32_t(i + 1u);
        if (src_slot >= NC_MAX_BATCH) {
            throw std::runtime_error("stitch_slot0_prepend_pages: too many extra slots");
        }
        const uint32_t base = slot_page_base_[src_slot];
        for (uint32_t p = 0u; p < extra_pages[i]; ++p) {
            if (dst >= max_pages) {
                throw std::runtime_error("stitch_slot0_prepend_pages: exceeded max_pages");
            }
            pt[dst++] = base + p;
        }
    }
    const uint32_t prepended_pages = dst;
    const uint32_t slot0_base = slot_page_base_[0];
    const uint32_t slot0_cap = active_batch_pages_;
    for (uint32_t p = 0u; p < slot0_cap && dst < max_pages; ++p) {
        pt[dst++] = slot0_base + p;
    }
    active_batch_pages_ = dst;
    for (size_t r = 0; r < sess_.num_chips(); ++r) {
        sess_.write_dram(r, 0u, base_cfg_.page_table_addr, pt.data(), pt.size() * sizeof(uint32_t));
    }
    return prepended_pages * NC_DSA_PAGE_TOKS;
}

void NcRuntime::zero_dsa_pages(uint32_t slot, uint32_t num_pages) {
    if (slot >= NC_MAX_BATCH) {
        throw std::runtime_error("zero_dsa_pages: slot out of range");
    }
    const uint32_t np = std::min(num_pages, active_batch_pages_);
    if (np == 0u) {
        return;
    }
    const uint32_t page0 = slot_page_base_[slot];
    const std::vector<uint8_t> zeros(size_t(np) * 2u * NC_DSA_BLK_BYTES, 0u);
    for (size_t r = 0; r < sess_.num_chips(); ++r) {
        for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
            if (blocks_[bi].mixer == MixerKind::Dsa) {
                const NcLayerDesc &ld = layers_[bi];
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    sess_.write_dram(r, ch, ld.state_primary_addr + page0 * ld.state_primary_stride, zeros.data(),
                                     zeros.size());
                }
            }
        }
        const NcLayerDesc &mld = layers_[NC_MTP_LAYER_IDX];
        if (mld.state_primary_addr != 0u) {
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.write_dram(r, ch, mld.state_primary_addr + page0 * mld.state_primary_stride, zeros.data(),
                                 zeros.size());
            }
        }
    }
}

void NcRuntime::decode_step(const NcDecodeArgs &args, std::vector<float> *logits_out, std::vector<float> *snaps_out,
                            NcStepTiming *timing_out, std::vector<NcTop64Row> *top64_out) {
    const uint32_t m_rows = uint32_t(args.token_ids.size());
    const NcActiveOverlay want_ovl = (m_rows <= 4u) ? NcActiveOverlay::DecodeB1 : NcActiveOverlay::Decode;
    if (active_ovl_ != want_ovl) {
        switch_overlay(want_ovl);
    }
    if (m_rows == 0u || m_rows > NC_MAX_M) {
        throw std::runtime_error("decode_step: m_rows must be in [1..32]");
    }
    if (args.pos_ids.size() != m_rows) {
        throw std::runtime_error("decode_step: pos_ids size mismatch");
    }
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const uint32_t u = (m < args.slot_ids.size()) ? args.slot_ids[m] : 0u;
        const uint32_t max_tok =
            std::max(active_batch_pages_, (u < NC_MAX_BATCH) ? slot_dynamic_pages_[u] : 0u) * NC_DSA_PAGE_TOKS;
        if (args.pos_ids[m] >= max_tok) {
            throw std::runtime_error("decode_step: pos " + std::to_string(args.pos_ids[m]) +
                                     " exceeds slot page capacity " + std::to_string(max_tok));
        }
    }

    // 1. Gather BF16 token embeddings from host-RAM mmap (0 GDDR6 bytes!) and stage to DRAM ch0 on all 4 chips
    uint16_t emb_buf[NC_MAX_M * kDim];
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const uint32_t tid = args.token_ids[m];
        if (tid >= kVocabSize) {
            throw std::runtime_error("decode_step: token_id out of range: " + std::to_string(tid));
        }
        std::memcpy(emb_buf + size_t(m) * kDim, tok_emb_ + size_t(tid) * kDim, kDim * sizeof(uint16_t));
    }

    const size_t chips = sess_.num_chips();
    const size_t emb_bytes = size_t(m_rows) * kDim * sizeof(uint16_t);
    for (size_t r = 0; r < chips; ++r) {
        sess_.write_dram(r, 0u, base_cfg_.embed_in_dram_addr, emb_buf, emb_bytes);
    }

    // 2. Build NcDecCmd and dispatch to all 4 Lead Cores simultaneously via zero-TLB-reprogram BAR0 window 0!
    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_DECODE_STEP;
    cmd.m_rows = m_rows;
    cmd.run_lm_head = args.run_lm_head ? 1u : 0u;
    cmd.lm_head_start = args.lm_head_start;
    cmd.max_blocks = args.max_blocks;
    cmd.dump_snaps = args.dump_snaps ? 1u : 0u;
    cmd.spec_verify_mode = args.spec_verify_mode ? (args.gdp_defer_chk ? 2u : 1u) : 0u;
    cmd.lmh_flags = args.lmh_flags;
    cmd.grammar_row_mask = args.grammar_row_mask;
    if (args.grammar_row_mask != 0u) {
        cmd.lmh_flags |= NC_LMH_FLAG_GRAMMAR_MASK;
    }
    if (top64_out != nullptr && (cmd.lmh_flags & NC_LMH_FLAG_TOP64) == 0u) {
        cmd.lmh_flags |= NC_LMH_FLAG_TOP64;
    }
    if (!args.lmh_row_idx.empty()) {
        cmd.lmh_flags |= NC_LMH_FLAG_SELECT_ROWS;
        cmd.lmh_row_cnt = uint32_t(std::min<size_t>(args.lmh_row_idx.size(), NC_MAX_M));
        for (uint32_t i = 0u; i < cmd.lmh_row_cnt; ++i) {
            cmd.lmh_row_idx[i] = args.lmh_row_idx[i];
        }
    }
    uint32_t max_u = 0u;
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const uint32_t u = (m < args.slot_ids.size()) ? args.slot_ids[m] : 0u;
        cmd.tok_user[m] = uint16_t(u);
        cmd.tok_pos[m] = args.pos_ids[m];
        max_u = std::max(max_u, u);
    }
    cmd.batch_size = max_u + 1u;
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        cmd.user_commit_state[u] = args.commit ? 1u : 0u;
        cmd.tok_base_pos[u] = args.tok_base_pos[u];
        cmd.spec_init_stage[u] = args.spec_init_stage[u];
        cmd.gdp_src_slot[u] = args.gdp_src_slot[u];
        for (uint32_t k = 0u; k < 4u; ++k) {
            cmd.gdp_dst_slot[u][k] = args.gdp_dst_slot[u][k];
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }

    poll_decode_done(seq, 30000u);
    const double host_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    const uint32_t lm_start = (args.lm_head_start < m_rows) ? args.lm_head_start : 0u;
    const uint32_t lm_rows = ((cmd.lmh_flags & NC_LMH_FLAG_SELECT_ROWS) != 0u) ? cmd.lmh_row_cnt : (m_rows - lm_start);
    const bool want_t64 = (top64_out != nullptr && args.run_lm_head);
    uint32_t cyc[6]{};
    if (want_t64 || timing_out != nullptr) {
        read_top64_and_cycles(want_t64 ? lm_rows : 0u, want_t64 ? top64_out : nullptr,
                              args.top64_hints.empty() ? nullptr : &args.top64_hints,
                              timing_out != nullptr ? cyc : nullptr);
    }

    if (timing_out != nullptr) {
        if (profile_enabled_) {
            const uint32_t root0 = sess_.grid(0u).coords[0];
            sess_.read_l1(0u, root0, NC_PROF_ADDR, timing_out->prof_cycles, sizeof(timing_out->prof_cycles));
        } else {
            std::memset(timing_out->prof_cycles, 0, sizeof(timing_out->prof_cycles));
        }
        timing_out->host_us = host_us;
        timing_out->device_cycles = cyc[0];
        timing_out->eth_cycles = cyc[1];
        for (int i = 0; i < 4; ++i) {
            timing_out->stage_cycles[i] = cyc[2 + i];
        }
        if (cached_dec_aiclk_mhz_ == 0u) {
            cached_dec_aiclk_mhz_ = sess_.is_silicon() ? sess_.live_aiclk_mhz(0u) : 1350u;
            if (cached_dec_aiclk_mhz_ == 0u) {
                cached_dec_aiclk_mhz_ = 1350u;
            }
        }
        timing_out->aiclk_mhz = cached_dec_aiclk_mhz_;
    }

    // 3. Optional readback of full 262,144 FP32 logits (un-striped across 8 channels x 4 chips!)
    if (logits_out != nullptr && args.run_lm_head) {
        const uint32_t rg = (lm_rows == 1u) ? 1u : ((lm_rows + 7u) >> 3);
        const uint32_t strip_b = (lm_rows == 1u) ? 64u : (rg * 512u);
        const uint32_t ch_bytes = 512u * strip_b;

        logits_out->assign(size_t(lm_rows) * kVocabSize, 0.0f);
        std::vector<float> ch_buf(ch_bytes / sizeof(float));
        for (size_t r = 0; r < chips; ++r) {
            const uint32_t chip_row0 = uint32_t(r) * 65536u;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.read_dram(r, ch, base_cfg_.logits_out_dram_addr, ch_buf.data(), ch_bytes);
                for (uint32_t slot = 0u; slot < 512u; ++slot) {
                    const uint32_t global_s = (slot << 3) | ch;
                    const uint32_t v0 = chip_row0 + (global_s << 4);
                    const float *sp = ch_buf.data() + size_t(slot) * (strip_b / sizeof(float));
                    if (lm_rows == 1u) {
                        std::memcpy(logits_out->data() + v0, sp, 16u * sizeof(float));
                    } else {
                        for (uint32_t mr = 0u; mr < lm_rows; ++mr) {
                            const uint32_t g = mr >> 3;
                            const uint32_t lr = mr & 7u;
                            std::memcpy(logits_out->data() + size_t(mr) * kVocabSize + v0, sp + g * 128u + lr * 16u,
                                        16u * sizeof(float));
                        }
                    }
                }
            }
        }
    }

    // 4. Optional readback of 41 block hidden snapshots [41, 3, 3072] FP32 from chip 0
    if (snaps_out != nullptr && args.dump_snaps) {
        snaps_out->resize(41u * NC_STREAMS * kDim);
        sess_.read_dram(0u, 0u, base_cfg_.snap_dram_addr, snaps_out->data(), snaps_out->size() * sizeof(float));
    }
}

void NcRuntime::prefill_chunk(const NcPrefillArgs &args, std::vector<float> *logits_out, std::vector<float> *snaps_out,
                              NcStepTiming *timing_out) {
    if (!prefill_weights_loaded_) {
        throw std::runtime_error("prefill_chunk: load_and_boot() was called with load_prefill_weights=false");
    }
    if (active_ovl_ != NcActiveOverlay::Prefill) {
        switch_overlay(NcActiveOverlay::Prefill);
    }
    const uint32_t C_real = uint32_t(args.token_ids.size());
    if (C_real == 0u || C_real > NC_PF_MAX_CHUNK) {
        throw std::runtime_error("prefill_chunk: C must be in [1.." + std::to_string(NC_PF_MAX_CHUNK) + "], got " +
                                 std::to_string(C_real));
    }
    if (args.slot >= NC_MAX_BATCH) {
        throw std::runtime_error("prefill_chunk: slot out of range");
    }
    const uint32_t slot_cap_pages = std::max(active_batch_pages_, slot_dynamic_pages_[args.slot]);
    if (args.start_pos + C_real > slot_cap_pages * NC_DSA_PAGE_TOKS) {
        throw std::runtime_error("prefill_chunk: end_pos " + std::to_string(args.start_pos + C_real) +
                                 " exceeds slot page capacity " + std::to_string(slot_cap_pages * NC_DSA_PAGE_TOKS));
    }

    const size_t chips = sess_.num_chips();
    static const bool s_no_sp_pad = []() {
        const char *e = std::getenv("NC_PF_NO_SP_PAD");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    static const uint32_t s_sp_pad_min = []() -> uint32_t {
        const char *e = std::getenv("NC_PF_SP_PAD_MIN");
        if (e != nullptr && e[0] != '\0') {
            const unsigned long v = std::strtoul(e, nullptr, 10);
            if (v >= 1u && v <= NC_PF_MAX_CHUNK) {
                return uint32_t(v);
            }
        }
        return 128u;
    }();
    const bool pad_to_sp = (chips == 4u) && !s_no_sp_pad && (C_real >= s_sp_pad_min) && ((C_real & 255u) != 0u);
    const uint32_t C = pad_to_sp ? ((C_real + 255u) & ~255u) : C_real;

    // 1. Gather C x 3072 BF16 embeddings from host-RAM mmap and stage 8-ch striped (ch = t&7) across all 4 chips
    //    (rows [C_real..C) zero-padded when pad_to_sp routes arbitrary C onto the 4-chip SP=4 fast path!)
    std::array<std::vector<uint16_t>, 8> emb_ch;
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (ch >= C) {
            continue;
        }
        const uint32_t n_ch = (C - 1u - ch) / 8u + 1u;
        emb_ch[ch].assign(size_t(n_ch) * kDim, 0u);
        for (uint32_t slot = 0u; slot < n_ch; ++slot) {
            const uint32_t idx = (slot << 3) | ch;
            if (idx >= C_real) {
                continue;
            }
            // --- S6_VISION ---
            if (args.embed_override_bf16 != nullptr && !args.embed_override_bf16->empty()) {
                std::memcpy(emb_ch[ch].data() + size_t(slot) * kDim,
                            args.embed_override_bf16->data() + size_t(idx) * kDim, kDim * sizeof(uint16_t));
                continue;
            }
            // --- /S6_VISION ---
            const uint32_t tid = args.token_ids[idx];
            if (tid >= kVocabSize) {
                throw std::runtime_error("prefill_chunk: token_id out of range: " + std::to_string(tid));
            }
            std::memcpy(emb_ch[ch].data() + size_t(slot) * kDim, tok_emb_ + size_t(tid) * kDim,
                        kDim * sizeof(uint16_t));
        }
    }

    auto stage_chip = [&](size_t r) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (!emb_ch[ch].empty()) {
                sess_.write_dram(r, ch, base_cfg_.pf_embed_dram_addr, emb_ch[ch].data(),
                                 emb_ch[ch].size() * sizeof(uint16_t));
            }
        }
    };
    if (sess_.is_silicon() && chips > 1u && C >= 256u) {
        std::vector<std::thread> ths;
        ths.reserve(chips - 1u);
        for (size_t r = 1u; r < chips; ++r) {
            ths.emplace_back(stage_chip, r);
        }
        stage_chip(0u);
        for (auto &t : ths) {
            t.join();
        }
    } else {
        for (size_t r = 0u; r < chips; ++r) {
            stage_chip(r);
        }
    }

    // 2. Dispatch NC_OP_PREFILL_CHUNK to all 4 Lead Cores simultaneously
    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_PREFILL_CHUNK;
    cmd.m_rows = C;
    cmd.batch_size = 1u;
    cmd.run_lm_head = args.run_lm_head ? 1u : 0u;
    cmd.lmh_flags = args.save_pf_hidden ? NC_LMH_FLAG_SAVE_PF_HIDDEN : 0u;
    if (args.profile_detail || (std::getenv("NC_PROFILE_DETAIL") != nullptr)) {
        cmd.lmh_flags |= NC_LMH_FLAG_PROF_DETAIL;
    }
    cmd.max_blocks = args.max_blocks;
    cmd.dump_snaps = args.dump_snaps ? 1u : 0u;
    cmd.tok_user[0] = uint16_t(args.slot);
    cmd.tok_pos[0] = args.start_pos;
    cmd.cache_arg1 = C_real;
    cmd.cache_arg2 = (args.mtp_h_row < NC_MAX_M) ? (args.mtp_h_row + 1u) : (args.slot + 1u);
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        cmd.user_commit_state[u] = args.commit ? 1u : 0u;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }

    poll_decode_done(seq, 120000u);
    const double host_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    if (timing_out != nullptr) {
        uint32_t cyc[6]{};
        sess_.read_l1(0u, sess_.grid(0u).coords[0], NC_DEC_CMD_ADDR + kDecCmdCyclesOff, cyc, sizeof(cyc));
        timing_out->host_us = host_us;
        // brisc_nc_pf publishes cycles >> 4 (units of 16 cycles -> wrap-free up to 80.8 s/chunk at 850 MHz)
        timing_out->device_cycles = uint64_t(cyc[0]) << 4;
        timing_out->eth_cycles = uint64_t(cyc[1]) << 4;
        for (int i = 0; i < 4; ++i) {
            timing_out->stage_cycles[i] = uint64_t(cyc[2 + i]) << 4;
        }
        timing_out->aiclk_mhz = sess_.is_silicon() ? sess_.live_aiclk_mhz(0u) : prefill_fmax_mhz_;
        if (timing_out->aiclk_mhz == 0u) {
            timing_out->aiclk_mhz = prefill_fmax_mhz_;
        }
    }

    // 3. Optional readback of last-token 262,144 FP32 logits (8-ch striped x 4 chips, identical to decode!)
    if (logits_out != nullptr && args.run_lm_head) {
        constexpr uint32_t kChBytes = 512u * 64u;
        logits_out->assign(kVocabSize, 0.0f);
        std::vector<float> ch_buf(kChBytes / sizeof(float));
        for (size_t r = 0; r < chips; ++r) {
            const uint32_t chip_row0 = uint32_t(r) * 65536u;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.read_dram(r, ch, base_cfg_.logits_out_dram_addr, ch_buf.data(), kChBytes);
                for (uint32_t slot = 0u; slot < 512u; ++slot) {
                    const uint32_t global_s = (slot << 3) | ch;
                    const uint32_t v0 = chip_row0 + (global_s << 4);
                    std::memcpy(logits_out->data() + v0, ch_buf.data() + size_t(slot) * 16u, 16u * sizeof(float));
                }
            }
        }
    }

    // 4. Optional readback of 41 block hidden snapshots [41, 3, 3072] FP32 from chip 0
    if (snaps_out != nullptr && args.dump_snaps) {
        snaps_out->resize(41u * NC_STREAMS * kDim);
        sess_.read_dram(0u, 0u, base_cfg_.snap_dram_addr, snaps_out->data(), snaps_out->size() * sizeof(float));
    }
}

void NcRuntime::prefill_prompt(const std::vector<uint32_t> &token_ids, uint32_t start_pos, uint32_t slot,
                               uint32_t chunk_size, bool run_lm_head_on_last, uint32_t max_blocks,
                               bool dump_snaps_on_last, std::vector<float> *logits_out, std::vector<float> *snaps_out,
                               NcStepTiming *total_timing_out) {
    if (chunk_size == 0u || chunk_size > NC_PF_MAX_CHUNK) {
        chunk_size = NC_PF_MAX_CHUNK;
    }
    NcStepTiming tot{};
    const size_t n = token_ids.size();
    for (size_t off = 0u; off < n; off += chunk_size) {
        const size_t cnt = std::min<size_t>(chunk_size, n - off);
        const bool is_last = (off + cnt == n);
        NcPrefillArgs a{};
        a.token_ids.assign(token_ids.begin() + ptrdiff_t(off), token_ids.begin() + ptrdiff_t(off + cnt));
        a.start_pos = start_pos + uint32_t(off);
        a.slot = slot;
        a.commit = true;
        a.run_lm_head = is_last && run_lm_head_on_last;
        a.max_blocks = max_blocks;
        a.dump_snaps = is_last && dump_snaps_on_last;
        NcStepTiming st{};
        prefill_chunk(a, is_last ? logits_out : nullptr, is_last ? snaps_out : nullptr, &st);
        tot.host_us += st.host_us;
        tot.device_cycles += st.device_cycles;
        tot.eth_cycles += st.eth_cycles;
        for (int i = 0; i < 4; ++i) {
            tot.stage_cycles[i] += st.stage_cycles[i];
        }
        tot.aiclk_mhz = st.aiclk_mhz;
    }
    if (total_timing_out != nullptr) {
        *total_timing_out = tot;
    }
}

void NcRuntime::mtp_prefill_chunk(const std::vector<uint32_t> &next_tok_ids, uint32_t start_pos, uint32_t slot,
                                  bool full_parity_mode, NcStepTiming *timing_out,
                                  const std::vector<uint16_t> *embed_override_bf16) {
    if (!mtp_loaded_ || !prefill_weights_loaded_) {
        throw std::runtime_error("mtp_prefill_chunk: requires both MTP and prefill weights loaded");
    }
    if (active_ovl_ != NcActiveOverlay::Prefill) {
        switch_overlay(NcActiveOverlay::Prefill);
    }
    const uint32_t C = uint32_t(next_tok_ids.size());
    if (C == 0u || C > NC_PF_MAX_CHUNK) {
        throw std::runtime_error("mtp_prefill_chunk: C must be in [1.." + std::to_string(NC_PF_MAX_CHUNK) + "]");
    }
    std::array<std::vector<uint16_t>, 8> emb_ch;
    for (uint32_t ch = 0u; ch < 8u; ++ch) {
        if (ch >= C) {
            continue;
        }
        const uint32_t n_ch = (C - 1u - ch) / 8u + 1u;
        emb_ch[ch].resize(size_t(n_ch) * kDim);
        for (uint32_t ch_slot = 0u; ch_slot < n_ch; ++ch_slot) {
            const uint32_t idx = (ch_slot << 3) | ch;
            if (embed_override_bf16 != nullptr && !embed_override_bf16->empty()) {
                std::memcpy(emb_ch[ch].data() + size_t(ch_slot) * kDim,
                            embed_override_bf16->data() + size_t(idx) * kDim, kDim * sizeof(uint16_t));
                continue;
            }
            const uint32_t tid = next_tok_ids[idx];
            if (tid >= kVocabSize) {
                throw std::runtime_error("mtp_prefill_chunk: token_id out of range");
            }
            std::memcpy(emb_ch[ch].data() + size_t(ch_slot) * kDim, tok_emb_ + size_t(tid) * kDim,
                        kDim * sizeof(uint16_t));
        }
    }
    const size_t chips = sess_.num_chips();
    // brisc_nc_pf.cpp:301-304: chips 0..1 read pf_embed_dram_addr, chips 2..3 read pf_hidden_dram_addr only!
    const size_t emb_chips = std::min<size_t>(chips, 2u);
    auto stage_chip = [&](size_t r) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            if (!emb_ch[ch].empty()) {
                sess_.write_dram(r, ch, base_cfg_.pf_embed_dram_addr, emb_ch[ch].data(),
                                 emb_ch[ch].size() * sizeof(uint16_t));
            }
        }
    };
    if (sess_.is_silicon() && emb_chips > 1u && C >= 256u) {
        std::thread t1(stage_chip, 1u);
        stage_chip(0u);
        t1.join();
    } else {
        for (size_t r = 0u; r < emb_chips; ++r) {
            stage_chip(r);
        }
    }
    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_MTP_PREFILL_CHUNK;
    cmd.m_rows = C;
    cmd.batch_size = 1u;
    cmd.dump_snaps = full_parity_mode ? 1u : 0u;
    cmd.tok_user[0] = uint16_t(slot);
    cmd.tok_pos[0] = start_pos;
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        cmd.user_commit_state[u] = 1u;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }
    poll_decode_done(seq, 120000u);
    const double host_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (timing_out != nullptr) {
        uint32_t cyc[6]{};
        sess_.read_l1(0u, sess_.grid(0u).coords[0], NC_DEC_CMD_ADDR + kDecCmdCyclesOff, cyc, sizeof(cyc));
        timing_out->host_us = host_us;
        timing_out->device_cycles = uint64_t(cyc[0]) << 4;
        timing_out->eth_cycles = uint64_t(cyc[1]) << 4;
        timing_out->aiclk_mhz = sess_.is_silicon() ? sess_.live_aiclk_mhz(0u) : prefill_fmax_mhz_;
        if (timing_out->aiclk_mhz == 0u) {
            timing_out->aiclk_mhz = prefill_fmax_mhz_;
        }
    }
}

void NcRuntime::prefill_prompt_with_mtp(const std::vector<uint32_t> &token_ids, uint32_t start_pos, uint32_t slot,
                                        uint32_t chunk_size, bool run_lm_head_on_last, std::vector<float> *logits_out,
                                        NcStepTiming *target_timing_out, NcStepTiming *mtp_timing_out) {
    if (chunk_size == 0u || chunk_size > NC_PF_MAX_CHUNK) {
        chunk_size = NC_PF_MAX_CHUNK;
    }
    NcStepTiming tot_tgt{}, tot_mtp{};
    const size_t n = token_ids.size();
    for (size_t off = 0u; off < n; off += chunk_size) {
        const size_t cnt = std::min<size_t>(chunk_size, n - off);
        const bool is_last = (off + cnt == n);
        NcPrefillArgs a{};
        a.token_ids.assign(token_ids.begin() + ptrdiff_t(off), token_ids.begin() + ptrdiff_t(off + cnt));
        a.start_pos = start_pos + uint32_t(off);
        a.slot = slot;
        a.commit = true;
        a.run_lm_head = is_last && run_lm_head_on_last;
        a.save_pf_hidden = true; // saves all cnt h[0..cnt-1] to pf_hidden + h[cnt-1] to mtp_hidden[slot]!
        a.max_blocks = NC_NUM_BLOCKS;
        a.dump_snaps = false;
        NcStepTiming st{};
        prefill_chunk(a, is_last ? logits_out : nullptr, nullptr, &st);
        tot_tgt.host_us += st.host_us;
        tot_tgt.device_cycles += st.device_cycles;
        tot_tgt.eth_cycles += st.eth_cycles;
        for (int i = 0; i < 4; ++i) {
            tot_tgt.stage_cycles[i] += st.stage_cycles[i];
        }
        tot_tgt.aiclk_mhz = st.aiclk_mhz;

        // Immediately run KV-only MTP prefill on [off .. min(off+cnt, n-1)) using h already sitting in pf_hidden!
        if (mtp_loaded_ && off + 1u < n) {
            const size_t mtp_cnt = std::min<size_t>(cnt, (n - 1u) - off);
            if (mtp_cnt > 0u) {
                std::vector<uint32_t> next_toks(token_ids.begin() + ptrdiff_t(off + 1u),
                                                token_ids.begin() + ptrdiff_t(off + 1u + mtp_cnt));
                NcStepTiming mst{};
                mtp_prefill_chunk(next_toks, start_pos + uint32_t(off), slot, false, &mst);
                tot_mtp.host_us += mst.host_us;
                tot_mtp.device_cycles += mst.device_cycles;
                tot_mtp.eth_cycles += mst.eth_cycles;
                tot_mtp.aiclk_mhz = mst.aiclk_mhz;
            }
        }
        if (n >= 16384u && (((off / chunk_size) + 1u) % 32u == 0u || is_last)) {
            std::printf("[prefill] slot=%u %zu/%zu toks (tgt=%.2fs mtp=%.2fs)\n", slot, off + cnt, n,
                        tot_tgt.host_us * 1e-6, tot_mtp.host_us * 1e-6);
            std::fflush(stdout);
        }
    }
    if (target_timing_out != nullptr) {
        *target_timing_out = tot_tgt;
    }
    if (mtp_timing_out != nullptr) {
        *mtp_timing_out = tot_mtp;
    }
}

void NcRuntime::mtp_step(const NcMtpStepArgs &args, std::vector<NcTop64Row> *top64_out, std::vector<float> *logits_out,
                         NcStepTiming *timing_out) {
    if (!mtp_loaded_) {
        throw std::runtime_error("mtp_step: MTP weights not loaded");
    }
    const uint32_t m_rows = uint32_t(args.token_ids.size());
    const NcActiveOverlay want_ovl =
        (m_rows <= 4u && !args.prefer_decode_b8) ? NcActiveOverlay::DecodeB1 : NcActiveOverlay::Decode;
    if (active_ovl_ != want_ovl) {
        switch_overlay(want_ovl);
    }
    if (m_rows == 0u || m_rows > NC_MAX_M) {
        throw std::runtime_error("mtp_step: m_rows must be in [1..32]");
    }
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const uint32_t u = (m < args.slot_ids.size()) ? args.slot_ids[m] : 0u;
        const uint32_t max_tok =
            std::max(active_batch_pages_, (u < NC_MAX_BATCH) ? slot_dynamic_pages_[u] : 0u) * NC_DSA_PAGE_TOKS;
        if (args.pos_ids[m] >= max_tok) {
            throw std::runtime_error("mtp_step: pos " + std::to_string(args.pos_ids[m]) +
                                     " exceeds slot page capacity " + std::to_string(max_tok));
        }
    }
    uint16_t emb_buf[NC_MAX_M * kDim];
    for (uint32_t m = 0u; m < m_rows; ++m) {
        if (args.embed_override_bf16 != nullptr && args.embed_override_bf16->size() == size_t(m_rows) * kDim) {
            std::memcpy(emb_buf + size_t(m) * kDim, args.embed_override_bf16->data() + size_t(m) * kDim,
                        kDim * sizeof(uint16_t));
            continue;
        }
        const uint32_t tid = args.token_ids[m];
        if (tid >= kVocabSize) {
            throw std::runtime_error("mtp_step: token_id out of range");
        }
        std::memcpy(emb_buf + size_t(m) * kDim, tok_emb_ + size_t(tid) * kDim, kDim * sizeof(uint16_t));
    }
    const size_t chips = sess_.num_chips();
    // Only chips 0..1 read embed_in_dram_addr in MTP (chips 2..3 read target/prev hidden states)!
    const size_t emb_chips = std::min<size_t>(chips, 2u);
    const size_t emb_bytes = size_t(m_rows) * kDim * sizeof(uint16_t);
    for (size_t r = 0; r < emb_chips; ++r) {
        sess_.write_dram(r, 0u, base_cfg_.embed_in_dram_addr, emb_buf, emb_bytes);
    }

    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_MTP_STEP;
    cmd.m_rows = m_rows;
    cmd.run_lm_head = args.run_lm_head ? 1u : 0u;
    cmd.mtp_use_prev_hidden = args.use_prev_hidden ? 1u : 0u;
    cmd.spec_verify_mode = args.spec_verify_mode ? 1u : 0u;
    cmd.lmh_flags = args.lmh_flags;
    cmd.grammar_row_mask = args.grammar_row_mask;
    if (args.grammar_row_mask != 0u) {
        cmd.lmh_flags |= NC_LMH_FLAG_GRAMMAR_MASK;
    }
    if (!args.run_lm_head) {
        cmd.lmh_flags &= ~NC_LMH_FLAG_SKIP_SAVE_H;
    }
    if (logits_out != nullptr) {
        // Ensure full logits are written to DRAM when requested
        cmd.lmh_flags &= ~NC_LMH_FLAG_SKIP_DRAM_LOGITS;
    }
    if (!args.lmh_row_idx.empty()) {
        cmd.lmh_flags |= NC_LMH_FLAG_SELECT_ROWS;
        cmd.lmh_row_cnt = uint32_t(std::min<size_t>(args.lmh_row_idx.size(), NC_MAX_M));
        for (uint32_t i = 0u; i < cmd.lmh_row_cnt; ++i) {
            cmd.lmh_row_idx[i] = args.lmh_row_idx[i];
        }
    }
    uint32_t max_u = 0u;
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const uint32_t u = (m < args.slot_ids.size()) ? args.slot_ids[m] : 0u;
        cmd.tok_user[m] = uint16_t(u);
        cmd.tok_pos[m] = args.pos_ids[m];
        cmd.mtp_h_src_row[m] = (m < args.h_src_row.size()) ? args.h_src_row[m] : uint8_t(m);
        max_u = std::max(max_u, u);
    }
    cmd.batch_size = max_u + 1u;
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        cmd.user_commit_state[u] = args.commit ? 1u : 0u;
        cmd.tok_base_pos[u] = args.tok_base_pos[u];
        cmd.spec_init_stage[u] = args.spec_init_stage[u];
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }
    poll_decode_done(seq, 30000u);
    const double host_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    const uint32_t lm_rows = ((cmd.lmh_flags & NC_LMH_FLAG_SELECT_ROWS) != 0u) ? cmd.lmh_row_cnt : m_rows;
    const bool want_t64 = (top64_out != nullptr && args.run_lm_head);
    uint32_t cyc[6]{};
    if (want_t64 || timing_out != nullptr) {
        read_top64_and_cycles(want_t64 ? lm_rows : 0u, want_t64 ? top64_out : nullptr,
                              args.top64_hints.empty() ? nullptr : &args.top64_hints,
                              timing_out != nullptr ? cyc : nullptr);
    }

    if (timing_out != nullptr) {
        if (profile_enabled_) {
            const uint32_t root0 = sess_.grid(0u).coords[0];
            sess_.read_l1(0u, root0, NC_PROF_ADDR, timing_out->prof_cycles, sizeof(timing_out->prof_cycles));
        } else {
            std::memset(timing_out->prof_cycles, 0, sizeof(timing_out->prof_cycles));
        }
        timing_out->host_us = host_us;
        timing_out->device_cycles = cyc[0];
        timing_out->eth_cycles = cyc[1];
        for (int i = 0; i < 4; ++i) {
            timing_out->stage_cycles[i] = cyc[2 + i];
        }
        if (cached_dec_aiclk_mhz_ == 0u) {
            cached_dec_aiclk_mhz_ = sess_.is_silicon() ? sess_.live_aiclk_mhz(0u) : 1350u;
            if (cached_dec_aiclk_mhz_ == 0u) {
                cached_dec_aiclk_mhz_ = 1350u;
            }
        }
        timing_out->aiclk_mhz = cached_dec_aiclk_mhz_;
    }
    if (logits_out != nullptr && args.run_lm_head) {
        const uint32_t rg = (lm_rows == 1u) ? 1u : ((lm_rows + 7u) >> 3);
        const uint32_t strip_b = (lm_rows == 1u) ? 64u : (rg * 512u);
        const uint32_t ch_bytes = 512u * strip_b;
        logits_out->assign(size_t(lm_rows) * kVocabSize, 0.0f);
        std::vector<float> ch_buf(ch_bytes / sizeof(float));
        for (size_t r = 0; r < chips; ++r) {
            const uint32_t chip_row0 = uint32_t(r) * 65536u;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.read_dram(r, ch, base_cfg_.draft_logits_dram_addr, ch_buf.data(), ch_bytes);
                for (uint32_t slot = 0u; slot < 512u; ++slot) {
                    const uint32_t global_s = (slot << 3) | ch;
                    const uint32_t v0 = chip_row0 + (global_s << 4);
                    const float *sp = ch_buf.data() + size_t(slot) * (strip_b / sizeof(float));
                    if (lm_rows == 1u) {
                        std::memcpy(logits_out->data() + v0, sp, 16u * sizeof(float));
                    } else {
                        for (uint32_t mr = 0u; mr < lm_rows; ++mr) {
                            const uint32_t g = mr >> 3;
                            const uint32_t lr = mr & 7u;
                            std::memcpy(logits_out->data() + size_t(mr) * kVocabSize + v0, sp + g * 128u + lr * 16u,
                                        16u * sizeof(float));
                        }
                    }
                }
            }
        }
    }
}

void NcRuntime::commit_spec(const NcCommitSpecArgs &args, NcStepTiming *timing_out) {
    if (args.user_mask == 0u) {
        return;
    }
    if (active_ovl_ != NcActiveOverlay::Decode && active_ovl_ != NcActiveOverlay::DecodeB1) {
        switch_overlay(NcActiveOverlay::DecodeB1);
    }
    const size_t chips = sess_.num_chips();
    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_COMMIT_SPEC;
    cmd.commit_user_mask = args.user_mask;
    for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
        cmd.commit_first_pos[u] = args.first_pos[u];
        cmd.commit_last_pos[u] = args.last_pos[u];
        cmd.commit_gdp_k[u] = args.gdp_k[u];
        cmd.commit_gdp_r[u] = args.gdp_r[u];
        cmd.gdp_src_slot[u] = args.gdp_src_slot[u];
        cmd.gdp_dst_slot[u][0] = args.gdp_dst_slot[u];
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }
    poll_decode_done(seq, 10000u);
    const double host_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (timing_out != nullptr) {
        uint32_t cyc[6]{};
        read_top64_and_cycles(0u, nullptr, nullptr, cyc);
        timing_out->host_us = host_us;
        timing_out->device_cycles = cyc[0];
        if (cached_dec_aiclk_mhz_ == 0u) {
            cached_dec_aiclk_mhz_ = sess_.is_silicon() ? sess_.live_aiclk_mhz(0u) : 1350u;
            if (cached_dec_aiclk_mhz_ == 0u) {
                cached_dec_aiclk_mhz_ = 1350u;
            }
        }
        timing_out->aiclk_mhz = cached_dec_aiclk_mhz_;
    }
}

void NcRuntime::read_top64_and_cycles(uint32_t n_rows, std::vector<NcTop64Row> *top64_out,
                                      const std::vector<NcTop64ReadHint> *hints, uint32_t cyc_out[6]) const {
    auto &nc_sess = const_cast<TtQb2Session &>(sess_);
    if (top64_out == nullptr || n_rows == 0u) {
        if (top64_out != nullptr) {
            top64_out->clear();
        }
        if (cyc_out != nullptr) {
            alignas(64) uint8_t hdr[NC_TOP64_HDR_BYTES]{};
            nc_sess.read_dram(0u, 0u, base_cfg_.top64_out_dram_addr, hdr, sizeof(hdr));
            std::memcpy(cyc_out, hdr + kDecCmdCyclesOff, 6u * sizeof(uint32_t));
        }
        return;
    }

    const uint32_t clamped = std::min<uint32_t>(n_rows, NC_MAX_M);
    alignas(64) uint8_t hdr_b0[NC_TOP64_HDR_BYTES + NC_MAX_M * sizeof(NcTop64Head)]{};
    const size_t b0_bytes = size_t(NC_TOP64_HDR_BYTES) + size_t(clamped) * sizeof(NcTop64Head);
    nc_sess.read_dram(0u, 0u, base_cfg_.top64_out_dram_addr, hdr_b0, b0_bytes);
    if (cyc_out != nullptr) {
        std::memcpy(cyc_out, hdr_b0 + kDecCmdCyclesOff, 6u * sizeof(uint32_t));
    }

    auto band0_is_exact = [](const NcTop64Head &h, const NcTop64ReadHint &ht) -> bool {
        if (!ht.allow_band0) {
            return false;
        }
        if (ht.temperature <= 0.0f || ht.top_k == 1u) {
            return true;
        }
        if (ht.top_k >= 1u && ht.top_k <= 7u) {
            return true;
        }
        if (!std::isnan(h.v7) && h.v7 <= -1e29f) {
            return true;
        }
        if (ht.min_p > 0.0f && ht.min_p <= 1.0f && ht.top_p >= 1.0f && ht.top_k == 0u) {
            const float v0 = h.val[0];
            if (std::isfinite(v0) && v0 > -1e29f && !std::isnan(h.v7) && !std::isnan(h.v63)) {
                const double w7 = std::exp((double(h.v7) - double(v0)) * (1.0 / double(ht.temperature)));
                const float cutoff = v0 + ht.temperature * std::log(ht.min_p);
                if (w7 < double(ht.min_p) && h.v63 < cutoff) {
                    return true;
                }
            }
        }
        return false;
    };

    top64_out->resize(clamped);
    const auto *heads = reinterpret_cast<const NcTop64Head *>(hdr_b0 + NC_TOP64_BAND0_OFF);
    uint32_t need_tail[NC_MAX_M]{};
    uint32_t need_cnt = 0u;
    for (uint32_t m = 0u; m < clamped; ++m) {
        const NcTop64Head &hd = heads[m];
        NcTop64Row &dst = (*top64_out)[m];
        for (uint32_t i = 0u; i < 7u; ++i) {
            dst.val[i] = hd.val[i];
            dst.idx[i] = hd.idx[i];
        }
        dst.max_val = hd.val[0];
        dst._pad[0] = 0.0f;
        dst._pad[1] = 0.0f;
        dst._pad[2] = 0.0f;
        const bool ok0 =
            (hints != nullptr && !hints->empty()) && band0_is_exact(hd, (*hints)[std::min<size_t>(m, hints->size() - 1u)]);
        if (ok0) {
            for (uint32_t i = 7u; i < 63u; ++i) {
                dst.val[i] = -1e30f;
                dst.idx[i] = 0u;
            }
            dst.val[63] = hd.v63;
            dst.idx[63] = 0u;
        } else {
            need_tail[need_cnt++] = m;
        }
    }

    if (need_cnt == 0u) {
        return;
    }

    const uint32_t first = need_tail[0];
    const uint32_t last = need_tail[need_cnt - 1u];
    const uint32_t span = last - first + 1u;
    if (span <= 2u * need_cnt) {
        alignas(64) NcTop64Tail tails[NC_MAX_M]{};
        nc_sess.read_dram(0u, 0u, base_cfg_.top64_out_dram_addr + NC_TOP64_BAND1_OFF + first * NC_TOP64_BAND1_STRIDE,
                          tails, size_t(span) * sizeof(NcTop64Tail));
        for (uint32_t k = 0u; k < need_cnt; ++k) {
            const uint32_t m = need_tail[k];
            const NcTop64Tail &tl = tails[m - first];
            NcTop64Row &dst = (*top64_out)[m];
            for (uint32_t i = 0u; i < 57u; ++i) {
                dst.val[7u + i] = tl.val[i];
                dst.idx[7u + i] = tl.idx[i];
            }
        }
    } else {
        alignas(64) NcTop64Tail tl{};
        for (uint32_t k = 0u; k < need_cnt; ++k) {
            const uint32_t m = need_tail[k];
            nc_sess.read_dram(0u, 0u, base_cfg_.top64_out_dram_addr + NC_TOP64_BAND1_OFF + m * NC_TOP64_BAND1_STRIDE,
                              &tl, sizeof(NcTop64Tail));
            NcTop64Row &dst = (*top64_out)[m];
            for (uint32_t i = 0u; i < 57u; ++i) {
                dst.val[7u + i] = tl.val[i];
                dst.idx[7u + i] = tl.idx[i];
            }
        }
    }
}

void NcRuntime::read_top64_rows(uint32_t n_rows, std::vector<NcTop64Row> &out) const {
    read_top64_and_cycles(n_rows, &out, nullptr, nullptr);
}

void NcRuntime::read_single_logit_row(bool is_draft, uint32_t total_lm_rows, uint32_t row_idx,
                                      std::vector<float> &out) const {
    const uint32_t dram_addr = is_draft ? base_cfg_.draft_logits_dram_addr : base_cfg_.logits_out_dram_addr;
    const uint32_t rg = (total_lm_rows == 1u) ? 1u : ((total_lm_rows + 7u) >> 3);
    const uint32_t strip_b = (total_lm_rows == 1u) ? 64u : (rg * 512u);
    const uint32_t ch_bytes = 512u * strip_b;
    const uint32_t g = row_idx >> 3;
    const uint32_t lr = row_idx & 7u;

    out.assign(kVocabSize, 0.0f);
    std::vector<float> ch_buf(ch_bytes / sizeof(float));
    auto &nc_sess = const_cast<TtQb2Session &>(sess_);
    for (size_t r = 0; r < sess_.num_chips(); ++r) {
        const uint32_t chip_row0 = uint32_t(r) * 65536u;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            nc_sess.read_dram(r, ch, dram_addr, ch_buf.data(), ch_bytes);
            for (uint32_t slot = 0u; slot < 512u; ++slot) {
                const uint32_t global_s = (slot << 3) | ch;
                const uint32_t v0 = chip_row0 + (global_s << 4);
                const float *sp = ch_buf.data() + size_t(slot) * (strip_b / sizeof(float));
                if (total_lm_rows == 1u) {
                    std::memcpy(out.data() + v0, sp, 16u * sizeof(float));
                } else {
                    std::memcpy(out.data() + v0, sp + g * 128u + lr * 16u, 16u * sizeof(float));
                }
            }
        }
    }
}

void NcRuntime::read_logit_rows_parallel(bool is_draft, uint32_t total_lm_rows, const std::vector<uint32_t> &want_rows,
                                         std::vector<std::vector<float>> &out_rows) const {
    out_rows.resize(want_rows.size());
    if (want_rows.empty()) {
        return;
    }
    for (auto &r : out_rows) {
        r.assign(kVocabSize, 0.0f);
    }
    const uint32_t dram_addr = is_draft ? base_cfg_.draft_logits_dram_addr : base_cfg_.logits_out_dram_addr;
    const uint32_t rg = (total_lm_rows == 1u) ? 1u : ((total_lm_rows + 7u) >> 3);
    const uint32_t strip_b = (total_lm_rows == 1u) ? 64u : (rg * 512u);
    const uint32_t ch_bytes = 512u * strip_b;
    const size_t chips = sess_.num_chips();
    auto &nc_sess = const_cast<TtQb2Session &>(sess_);
    auto worker = [&](size_t r) {
        const uint32_t chip_row0 = uint32_t(r) * 65536u;
        std::vector<float> ch_buf(ch_bytes / sizeof(float));
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            nc_sess.read_dram(r, ch, dram_addr, ch_buf.data(), ch_bytes);
            for (uint32_t slot = 0u; slot < 512u; ++slot) {
                const uint32_t global_s = (slot << 3) | ch;
                const uint32_t v0 = chip_row0 + (global_s << 4);
                const float *sp = ch_buf.data() + size_t(slot) * (strip_b / sizeof(float));
                for (size_t wi = 0u; wi < want_rows.size(); ++wi) {
                    const uint32_t row_idx = want_rows[wi];
                    if (total_lm_rows == 1u) {
                        std::memcpy(out_rows[wi].data() + v0, sp, 16u * sizeof(float));
                    } else {
                        const uint32_t g = row_idx >> 3;
                        const uint32_t lr = row_idx & 7u;
                        std::memcpy(out_rows[wi].data() + v0, sp + g * 128u + lr * 16u, 16u * sizeof(float));
                    }
                }
            }
        }
    };
    std::vector<std::thread> ths;
    ths.reserve(chips);
    for (size_t r = 1u; r < chips; ++r) {
        ths.emplace_back(worker, r);
    }
    if (chips > 0u) {
        worker(0u);
    }
    for (auto &t : ths) {
        t.join();
    }
}

void NcRuntime::compute_logit_rows_parallel(bool is_mtp, const std::vector<uint32_t> &h_row_indices,
                                            bool use_draft_bfp4, std::vector<std::vector<float>> &out_rows) {
    out_rows.clear();
    if (h_row_indices.empty()) {
        return;
    }
    const uint32_t n_rows = uint32_t(std::min<size_t>(h_row_indices.size(), NC_MAX_M));
    if (nc_lmh_only_needs_single_row_loop(is_mtp, n_rows)) {
        // `brisc_nc_dec.cpp:run_lmh_only` only reads `g_mtp_h_in_streams` when `cmd.lmh_row_cnt == 1u`;
        // loop single-row calls when `is_mtp && n_rows > 1u` so >=2 simultaneous MTP fallback rows
        // (e.g. under `want_logprobs` / `top_p < 1`) never fall through to stale `mtp_step_h_dram_addr`.
        out_rows.resize(n_rows);
        for (uint32_t i = 0u; i < n_rows; ++i) {
            compute_single_logit_row(true, h_row_indices[i], use_draft_bfp4, out_rows[i]);
        }
        return;
    }
    if (active_ovl_ != NcActiveOverlay::Decode && active_ovl_ != NcActiveOverlay::DecodeB1) {
        switch_overlay((n_rows <= 4u) ? NcActiveOverlay::DecodeB1 : NcActiveOverlay::Decode);
    } else if (n_rows > 4u && active_ovl_ == NcActiveOverlay::DecodeB1) {
        switch_overlay(NcActiveOverlay::Decode);
    }
    const size_t chips = sess_.num_chips();
    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_LMH_ONLY;
    cmd.m_rows = NC_MAX_M;
    cmd.mtp_use_prev_hidden = is_mtp ? 1u : 0u;
    cmd.lmh_flags = NC_LMH_FLAG_SELECT_ROWS | (use_draft_bfp4 ? NC_LMH_FLAG_USE_DRAFT : 0u);
    cmd.lmh_row_cnt = n_rows;
    for (uint32_t i = 0u; i < n_rows; ++i) {
        cmd.lmh_row_idx[i] = uint8_t(h_row_indices[i]);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }
    poll_decode_done(seq, 10000u);
    const bool read_draft_buf = is_mtp && (base_cfg_.draft_logits_dram_addr != 0u);
    std::vector<uint32_t> local_idx(n_rows);
    for (uint32_t i = 0u; i < n_rows; ++i) {
        local_idx[i] = i;
    }
    read_logit_rows_parallel(read_draft_buf, n_rows, local_idx, out_rows);
}

void NcRuntime::compute_single_logit_row(bool is_mtp, uint32_t h_row_idx, bool use_draft_bfp4,
                                         std::vector<float> &out) {
    std::vector<std::vector<float>> rows;
    compute_logit_rows_parallel(is_mtp, {h_row_idx}, use_draft_bfp4, rows);
    if (!rows.empty()) {
        out = std::move(rows[0]);
    } else {
        out.clear();
    }
}

void NcRuntime::run_lmh_only_top64(uint32_t h_row_idx, bool is_mtp, bool use_draft_bfp4, bool use_grammar_mask,
                                   NcTop64Row &out_row) {
    if (active_ovl_ != NcActiveOverlay::Decode && active_ovl_ != NcActiveOverlay::DecodeB1) {
        switch_overlay(NcActiveOverlay::DecodeB1);
    }
    const size_t chips = sess_.num_chips();
    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_LMH_ONLY;
    cmd.m_rows = NC_MAX_M;
    cmd.mtp_use_prev_hidden = is_mtp ? 1u : 0u;
    cmd.lmh_flags = NC_LMH_FLAG_SELECT_ROWS | NC_LMH_FLAG_TOP64 | NC_LMH_FLAG_SKIP_DRAM_LOGITS |
                    (use_draft_bfp4 ? NC_LMH_FLAG_USE_DRAFT : 0u) |
                    (use_grammar_mask ? NC_LMH_FLAG_GRAMMAR_MASK : 0u);
    cmd.grammar_row_mask = use_grammar_mask ? 1u : 0u;
    cmd.lmh_row_cnt = 1u;
    cmd.lmh_row_idx[0] = uint8_t(h_row_idx);
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }
    poll_decode_done(seq, 10000u);
    std::vector<NcTop64Row> rows;
    read_top64_rows(1u, rows);
    out_row = rows[0];
}

void NcRuntime::upload_grammar_mask(uint32_t row_idx, const uint16_t *masks_4chips) {
    if (row_idx >= 24u || masks_4chips == nullptr) {
        throw std::runtime_error("upload_grammar_mask: row_idx out of range");
    }
    const uint32_t dst = base_cfg_.grammar_mask_dram_addr + row_idx * 8192u;
    const size_t chips = sess_.num_chips();
    for (size_t r = 0; r < chips; ++r) {
        sess_.write_dram(r, 0u, dst, masks_4chips + r * 4096u, 8192u);
    }
}

void NcRuntime::write_page_table_slot(uint32_t slot, const uint32_t *pages, uint32_t n_pages) {
    if (slot >= NC_MAX_BATCH || n_pages > base_cfg_.max_pages_per_user) {
        throw std::runtime_error("write_page_table_slot: slot or n_pages out of range");
    }
    slot_dynamic_pages_[slot] = n_pages;
    if (n_pages == 0u || pages == nullptr) {
        return;
    }
    const uint32_t dst = base_cfg_.page_table_addr + slot * base_cfg_.max_pages_per_user * 4u;
    const size_t chips = sess_.num_chips();
    for (size_t r = 0; r < chips; ++r) {
        sess_.write_dram(r, 0u, dst, pages, size_t(n_pages) * sizeof(uint32_t));
    }
}

void NcRuntime::cache_copy(uint32_t dir, uint32_t snap_slot, uint32_t slot, uint32_t gdp_phys_slot,
                           uint32_t mtp_h_row) {
    if (snap_slot >= base_cfg_.num_snap_slots || slot >= NC_MAX_BATCH || gdp_phys_slot >= NC_GDP_TOTAL_SLOTS) {
        throw std::runtime_error("cache_copy: argument out of range");
    }
    if (active_ovl_ != NcActiveOverlay::Decode && active_ovl_ != NcActiveOverlay::DecodeB1) {
        switch_overlay(NcActiveOverlay::DecodeB1);
    }
    const size_t chips = sess_.num_chips();
    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_CACHE_COPY;
    cmd.cache_arg0 = dir;
    cmd.cache_arg1 = snap_slot;
    const uint32_t h_enc = (mtp_h_row < NC_MAX_M) ? (mtp_h_row + 1u) : 0u;
    cmd.cache_arg2 = (slot & 0xFFu) | ((gdp_phys_slot & 0xFFu) << 8) | ((h_enc & 0xFFu) << 16);
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }
    poll_decode_done(seq, 10000u);
}

void NcRuntime::zero_slot_fast(uint32_t slot, uint32_t gdp_phys_slot, uint32_t mtp_h_row) {
    cache_copy(1u, base_cfg_.num_snap_slots - 1u, slot, gdp_phys_slot, mtp_h_row);
}

void NcRuntime::page_clone(uint32_t src_pid, uint32_t dst_pid) {
    if (src_pid >= base_cfg_.max_pages_per_user || dst_pid >= base_cfg_.max_pages_per_user) {
        throw std::runtime_error("page_clone: page id out of range");
    }
    if (src_pid == dst_pid) {
        return;
    }
    if (active_ovl_ != NcActiveOverlay::Decode && active_ovl_ != NcActiveOverlay::DecodeB1) {
        switch_overlay(NcActiveOverlay::DecodeB1);
    }
    const size_t chips = sess_.num_chips();
    const uint32_t seq = ++dec_cmd_seq_;
    NcDecCmd cmd{};
    cmd.go = seq;
    cmd.op = NC_OP_PAGE_CLONE;
    cmd.cache_arg0 = src_pid;
    cmd.cache_arg1 = dst_pid;
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1(r, root, NC_DEC_CMD_ADDR + kDecCmdBodyOff,
                       reinterpret_cast<const uint8_t *>(&cmd) + kDecCmdBodyOff, kDecCmdBodyBytes);
    }
    for (size_t r = 0; r < chips; ++r) {
        const uint32_t root = sess_.grid(r).coords[0];
        sess_.write_l1_u32(r, root, NC_DEC_CMD_ADDR, seq);
    }
    poll_decode_done(seq, 10000u);
}

void NcRuntime::read_mtp_step_h(uint32_t row_idx, std::vector<float> &out) const {
    std::vector<uint16_t> bf(kDim);
    const_cast<TtQb2Session &>(sess_).read_dram(0u, 0u, base_cfg_.mtp_step_h_dram_addr + row_idx * kDim * 2u, bf.data(),
                                                kDim * sizeof(uint16_t));
    out.resize(kDim);
    for (uint32_t i = 0u; i < kDim; ++i) {
        const uint32_t bits = uint32_t(bf[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(float));
    }
}

void NcRuntime::read_mtp_hidden(uint32_t row_idx, std::vector<float> &out) const {
    std::vector<uint16_t> bf(kDim);
    const_cast<TtQb2Session &>(sess_).read_dram(0u, 0u, base_cfg_.mtp_hidden_dram_addr + row_idx * kDim * 2u, bf.data(),
                                                kDim * sizeof(uint16_t));
    out.resize(kDim);
    for (uint32_t i = 0u; i < kDim; ++i) {
        const uint32_t bits = uint32_t(bf[i]) << 16;
        std::memcpy(&out[i], &bits, sizeof(float));
    }
}

void NcRuntime::write_mtp_hidden(uint32_t row_idx, const std::vector<uint16_t> &bf16_row) {
    if (bf16_row.size() != kDim) {
        throw std::runtime_error("write_mtp_hidden: expected 3072 BF16 values");
    }
    for (size_t r = 0; r < sess_.num_chips(); ++r) {
        sess_.write_dram(r, 0u, base_cfg_.mtp_hidden_dram_addr + row_idx * kDim * 2u, bf16_row.data(),
                         kDim * sizeof(uint16_t));
    }
}

void NcRuntime::write_pf_hidden_rows(const std::vector<uint16_t> &bf16_rows, uint32_t num_rows) {
    if (bf16_rows.size() < size_t(num_rows) * kDim || num_rows > NC_PF_MAX_CHUNK) {
        throw std::runtime_error("write_pf_hidden_rows: invalid row count");
    }
    for (size_t r = 0; r < sess_.num_chips(); ++r) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            const uint32_t n_ch = (num_rows > ch) ? (((num_rows - 1u - ch) >> 3) + 1u) : 0u;
            if (n_ch == 0u) {
                continue;
            }
            std::vector<uint16_t> buf(size_t(n_ch) * kDim);
            for (uint32_t i = 0u; i < n_ch; ++i) {
                const uint32_t t = (i << 3) | ch;
                std::memcpy(buf.data() + size_t(i) * kDim, bf16_rows.data() + size_t(t) * kDim, kDim * sizeof(uint16_t));
            }
            sess_.write_dram(r, ch, base_cfg_.pf_hidden_dram_addr, buf.data(), buf.size() * sizeof(uint16_t));
        }
    }
}

void NcRuntime::read_gdp_state_phys(uint32_t gdp_idx, uint32_t phys_slot, std::vector<float> &ssm_out,
                                    std::vector<uint16_t> &conv_out) const {
    read_gdp_state(gdp_idx, phys_slot, ssm_out, conv_out);
}

void NcRuntime::read_dsa_tail_layer(uint32_t layer_idx, uint32_t tail_slot, std::vector<uint8_t> &tail_out) const {
    if (layer_idx >= NC_TOTAL_LAYERS) {
        throw std::runtime_error("Invalid layer_idx");
    }
    const NcLayerDesc &ld = layers_[layer_idx];
    tail_out.resize(20480u);
    const_cast<TtQb2Session &>(sess_).read_dram(0u, 0u, ld.state_aux_addr + tail_slot * ld.state_aux_stride,
                                                tail_out.data(), tail_out.size());
}

void NcRuntime::read_dsa_page_layer(uint32_t layer_idx, uint32_t page_id, std::vector<uint8_t> &page_out) const {
    if (layer_idx >= NC_TOTAL_LAYERS) {
        throw std::runtime_error("Invalid layer_idx");
    }
    const NcLayerDesc &ld = layers_[layer_idx];
    page_out.resize(16u * NC_DSA_BLK_BYTES);
    auto &nc_sess = const_cast<TtQb2Session &>(sess_);
    for (uint32_t bip = 0u; bip < 16u; ++bip) {
        const uint32_t ch = bip & 7u;
        const uint32_t sl = bip >> 3;
        nc_sess.read_dram(0u, ch, ld.state_primary_addr + page_id * ld.state_primary_stride + sl * NC_DSA_BLK_BYTES,
                          page_out.data() + size_t(bip) * NC_DSA_BLK_BYTES, NC_DSA_BLK_BYTES);
    }
}

void NcRuntime::snapshot_prefix_state(uint32_t slot, uint32_t live_gdp_phys_slot, uint32_t prompt_len,
                                      NcPrefixCacheSnap &snap, uint32_t mtp_h_row) const {
    snap = NcPrefixCacheSnap{};
    snap.prompt_len = prompt_len;
    snap.num_pages = (prompt_len + NC_DSA_PAGE_TOKS - 1u) / NC_DSA_PAGE_TOKS;
    if (snap.num_pages > active_batch_pages_) {
        throw std::runtime_error("snapshot_prefix_state: prompt_len exceeds active_batch_pages_");
    }
    const uint32_t h_row = (mtp_h_row < NC_MAX_M) ? mtp_h_row : slot;
    const uint32_t page0 = slot_page_base_[slot];
    auto &nc_sess = const_cast<TtQb2Session &>(sess_);

    std::vector<uint32_t> gdp_layers, dsa_layers;
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        if (blocks_[bi].mixer == MixerKind::Gdp) {
            gdp_layers.push_back(bi);
        } else {
            dsa_layers.push_back(bi);
        }
    }
    dsa_layers.push_back(NC_MTP_LAYER_IDX); // 9th DSA KV layer (MTP layer 8)!

    const uint32_t ssm_ch_b = 12u * 2048u;
    const uint32_t conv_ch_b = 9u * 512u;
    const uint32_t conv_b = 8u * conv_ch_b;
    const uint32_t page_ch_b = 2u * NC_DSA_BLK_BYTES;
    const uint32_t tail_b = 20480u;

    for (size_t r = 0; r < 4u; ++r) {
        snap.gdp_ssm[r].resize(gdp_layers.size() * 8u * ssm_ch_b);
        snap.gdp_conv[r].resize(gdp_layers.size() * conv_b);
        for (size_t gi = 0; gi < gdp_layers.size(); ++gi) {
            const NcLayerDesc &ld = layers_[gdp_layers[gi]];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                nc_sess.read_dram(r, ch, ld.state_primary_addr + live_gdp_phys_slot * ld.state_primary_stride,
                                  snap.gdp_ssm[r].data() + (gi * 8u + ch) * ssm_ch_b, ssm_ch_b);
                nc_sess.read_dram(r, ch, ld.state_aux_addr + live_gdp_phys_slot * ld.state_aux_stride,
                                  snap.gdp_conv[r].data() + (gi * 8u + ch) * conv_ch_b, conv_ch_b);
            }
        }
        snap.dsa_pages[r].resize(dsa_layers.size() * size_t(snap.num_pages) * 8u * page_ch_b);
        snap.dsa_tails[r].resize(dsa_layers.size() * tail_b);
        for (size_t di = 0; di < dsa_layers.size(); ++di) {
            const NcLayerDesc &ld = layers_[dsa_layers[di]];
            if (snap.num_pages > 0u) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    nc_sess.read_dram(r, ch, ld.state_primary_addr + page0 * ld.state_primary_stride,
                                      snap.dsa_pages[r].data() +
                                          (di * 8u + ch) * size_t(snap.num_pages) * page_ch_b,
                                      size_t(snap.num_pages) * page_ch_b);
                }
            }
            nc_sess.read_dram(r, 0u, ld.state_aux_addr + slot * ld.state_aux_stride,
                              snap.dsa_tails[r].data() + di * tail_b, tail_b);
        }
        snap.mtp_h[r].resize(kDim);
        nc_sess.read_dram(r, 0u, base_cfg_.mtp_hidden_dram_addr + h_row * kDim * 2u, snap.mtp_h[r].data(),
                          kDim * sizeof(uint16_t));
    }
}

void NcRuntime::restore_prefix_state(uint32_t slot, uint32_t dst_gdp_phys_slot, const NcPrefixCacheSnap &snap,
                                     uint32_t mtp_h_row) {
    if (snap.num_pages > active_batch_pages_) {
        throw std::runtime_error("restore_prefix_state: snap.num_pages exceeds active_batch_pages_");
    }
    const uint32_t h_row = (mtp_h_row < NC_MAX_M) ? mtp_h_row : slot;
    const uint32_t page0 = slot_page_base_[slot];
    std::vector<uint32_t> gdp_layers, dsa_layers;
    for (uint32_t bi = 0u; bi < kNumBlocks; ++bi) {
        if (blocks_[bi].mixer == MixerKind::Gdp) {
            gdp_layers.push_back(bi);
        } else {
            dsa_layers.push_back(bi);
        }
    }
    dsa_layers.push_back(NC_MTP_LAYER_IDX);

    const uint32_t ssm_ch_b = 12u * 2048u;
    const uint32_t conv_ch_b = 9u * 512u;
    const uint32_t page_ch_b = 2u * NC_DSA_BLK_BYTES;
    const uint32_t tail_b = 20480u;

    for (size_t r = 0; r < 4u; ++r) {
        for (size_t gi = 0; gi < gdp_layers.size(); ++gi) {
            const NcLayerDesc &ld = layers_[gdp_layers[gi]];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                sess_.write_dram(r, ch, ld.state_primary_addr + dst_gdp_phys_slot * ld.state_primary_stride,
                                 snap.gdp_ssm[r].data() + (gi * 8u + ch) * ssm_ch_b, ssm_ch_b);
                sess_.write_dram(r, ch, ld.state_aux_addr + dst_gdp_phys_slot * ld.state_aux_stride,
                                 snap.gdp_conv[r].data() + (gi * 8u + ch) * conv_ch_b, conv_ch_b);
            }
        }
        for (size_t di = 0; di < dsa_layers.size(); ++di) {
            const NcLayerDesc &ld = layers_[dsa_layers[di]];
            if (snap.num_pages > 0u) {
                for (uint32_t ch = 0u; ch < 8u; ++ch) {
                    sess_.write_dram(r, ch, ld.state_primary_addr + page0 * ld.state_primary_stride,
                                     snap.dsa_pages[r].data() +
                                         (di * 8u + ch) * size_t(snap.num_pages) * page_ch_b,
                                     size_t(snap.num_pages) * page_ch_b);
                }
            }
            sess_.write_dram(r, 0u, ld.state_aux_addr + slot * ld.state_aux_stride,
                             snap.dsa_tails[r].data() + di * tail_b, tail_b);
        }
        sess_.write_dram(r, 0u, base_cfg_.mtp_hidden_dram_addr + h_row * kDim * 2u, snap.mtp_h[r].data(),
                         kDim * sizeof(uint16_t));
    }
}

void NcRuntime::read_gdp_state(uint32_t gdp_idx, uint32_t slot, std::vector<float> &ssm_out,
                               std::vector<uint16_t> &conv_out) const {
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < kNumBlocks; ++i) {
        if (blocks_[i].gdp_idx == gdp_idx) {
            bi = i;
            break;
        }
    }
    if (bi == 0xFFFFFFFFu) {
        throw std::runtime_error("Invalid gdp_idx");
    }
    const NcLayerDesc &ld = layers_[bi];
    // Total across 4 chips: [24 heads, 128, 64] FP32 = 196,608 floats; conv: [4 chips, 4224, 4] BF16
    ssm_out.resize(24u * 128u * 64u);
    conv_out.resize(4u * 4224u * 4u);
    auto &nc_sess = const_cast<TtQb2Session &>(sess_);
    std::vector<float> ch_buf(12u * 512u);
    for (size_t r = 0; r < 4u; ++r) {
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            nc_sess.read_dram(r, ch, ld.state_primary_addr + slot * ld.state_primary_stride, ch_buf.data(),
                              ch_buf.size() * sizeof(float));
            for (uint32_t cs = 0u; cs < 12u; ++cs) {
                const uint32_t sl = (cs << 3) | ch; // 0..95
                const uint32_t h_local = sl >> 4;   // 0..5
                const uint32_t sg = sl & 15u;       // 0..15 (4 dv columns)
                const uint32_t h_global = uint32_t(r) * 6u + h_local;
                const float *src = ch_buf.data() + cs * 512u;
                for (uint32_t k = 0u; k < 128u; ++k) {
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        ssm_out[(h_global * 128u + k) * 64u + sg * 4u + j] = src[j * 128u + k];
                    }
                }
            }
        }
        std::array<std::vector<uint16_t>, 8> raw_conv_ch;
        for (uint32_t ch = 0u; ch < 8u; ++ch) {
            raw_conv_ch[ch].resize(9u * 256u);
            nc_sess.read_dram(r, ch, ld.state_aux_addr + slot * ld.state_aux_stride, raw_conv_ch[ch].data(),
                              raw_conv_ch[ch].size() * sizeof(uint16_t));
        }
        for (uint32_t cb = 0u; cb < 66u; ++cb) {
            const uint16_t *cb_src = raw_conv_ch[cb & 7u].data() + (cb >> 3) * 256u;
            for (uint32_t j = 0u; j < 64u; ++j) {
                uint16_t *dst = conv_out.data() + (r * 4224u + cb * 64u + j) * 4u;
                for (uint32_t tap = 0u; tap < 4u; ++tap) {
                    dst[tap] = cb_src[tap * 64u + j];
                }
            }
        }
    }
}

void NcRuntime::read_dsa_tail(uint32_t dsa_idx, uint32_t slot, std::vector<uint8_t> &tail_out) const {
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < kNumBlocks; ++i) {
        if (blocks_[i].dsa_idx == dsa_idx) {
            bi = i;
            break;
        }
    }
    if (bi == 0xFFFFFFFFu) {
        throw std::runtime_error("Invalid dsa_idx");
    }
    const NcLayerDesc &ld = layers_[bi];
    tail_out.resize(20480u);
    const_cast<TtQb2Session &>(sess_).read_dram(0u, 0u, ld.state_aux_addr + slot * ld.state_aux_stride, tail_out.data(),
                                                tail_out.size());
}

void NcRuntime::read_dsa_page(uint32_t dsa_idx, uint32_t page_id, std::vector<uint8_t> &page_out) const {
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < kNumBlocks; ++i) {
        if (blocks_[i].dsa_idx == dsa_idx) {
            bi = i;
            break;
        }
    }
    if (bi == 0xFFFFFFFFu) {
        throw std::runtime_error("Invalid dsa_idx");
    }
    const NcLayerDesc &ld = layers_[bi];
    page_out.resize(16u * NC_DSA_BLK_BYTES);
    auto &nc_sess = const_cast<TtQb2Session &>(sess_);
    for (uint32_t bip = 0u; bip < 16u; ++bip) {
        const uint32_t ch = bip & 7u;
        const uint32_t slot = bip >> 3;
        nc_sess.read_dram(0u, ch, ld.state_primary_addr + page_id * ld.state_primary_stride + slot * NC_DSA_BLK_BYTES,
                          page_out.data() + size_t(bip) * NC_DSA_BLK_BYTES, NC_DSA_BLK_BYTES);
    }
}

// ============================================================================
// CLI: tt-lab nc-verify & tt-lab nc-bench
// ============================================================================

int run_nc_verify_cli(int argc, char **argv) {
    std::string ttq_path;
    std::string golden_path;
    bool test_br_verifier = true;
    bool test_rollback = true;
    uint32_t max_blocks = kNumBlocks;
    uint32_t decode_steps = 4u;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ttq" && i + 1 < argc) {
            ttq_path = argv[++i];
        } else if (a == "--golden" && i + 1 < argc) {
            golden_path = argv[++i];
        } else if (a == "--max-blocks" && i + 1 < argc) {
            max_blocks = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--decode-steps" && i + 1 < argc) {
            decode_steps = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--no-br") {
            test_br_verifier = false;
        } else if (a == "--no-rollback") {
            test_rollback = false;
        }
    }

    if (ttq_path.empty() || golden_path.empty()) {
        std::fprintf(stderr, "nc-verify requires --ttq <model.ttq> --golden <golden.npz>\n");
        return 2;
    }

    const auto npz = load_npz(golden_path);
    const auto &prompt_arr = npz.at("prompt_ids");
    const auto &gen_arr = npz.at("gen_ids");
    const auto &pf_snaps_arr = npz.at("prefill_block_snaps");
    const auto &pf_logits_arr = npz.at("prefill_logits");
    const auto &dec_logits_arr = npz.at("decode_logits");

    const size_t P = prompt_arr.numel();
    const size_t D = gen_arr.numel();
    std::vector<uint32_t> prompt_ids(P), gen_ids(D);
    if (prompt_arr.dtype.find("i8") != std::string::npos) {
        for (size_t i = 0; i < P; ++i) {
            prompt_ids[i] = uint32_t(prompt_arr.as_i64()[i]);
        }
    } else {
        for (size_t i = 0; i < P; ++i) {
            prompt_ids[i] = uint32_t(prompt_arr.as_i32()[i]);
        }
    }
    if (gen_arr.dtype.find("i8") != std::string::npos) {
        for (size_t i = 0; i < D; ++i) {
            gen_ids[i] = uint32_t(gen_arr.as_i64()[i]);
        }
    } else {
        for (size_t i = 0; i < D; ++i) {
            gen_ids[i] = uint32_t(gen_arr.as_i32()[i]);
        }
    }

    std::printf("[nc-verify] Golden: %s (P=%zu, D=%zu, max_blocks=%u)\n", golden_path.c_str(), P, D, max_blocks);

    NcRuntime rt;
    rt.load_and_boot(ttq_path, TtFirmwareBackend::silicon, nullptr, false, max_blocks);
    rt.reset_slot(0u);

    // 1. Feed all P prompt tokens step-by-step through 4-chip overlay_decode!
    std::vector<float> logits, snaps;
    NcStepTiming timing{};
    for (size_t p = 0; p < P; ++p) {
        const bool last = (p + 1u == P);
        NcDecodeArgs a{};
        a.token_ids = {prompt_ids[p]};
        a.pos_ids = {uint32_t(p)};
        a.slot_ids = {0u};
        a.parent_pos = {0xFFFFFFFFu};
        a.commit = true;
        a.run_lm_head = last;
        a.max_blocks = max_blocks;
        a.dump_snaps = last;
        rt.decode_step(a, last ? &logits : nullptr, last ? &snaps : nullptr, &timing);
    }

    std::printf("\n=== 40-Block Hidden Snapshot Parity vs PyTorch FP32/BF16 Golden (pos=%zu, 3 streams x 3072) ===\n",
                P - 1u);
    const float *ref_snaps = pf_snaps_arr.as_f32();
    constexpr size_t kSnapElems = size_t(NC_STREAMS) * kDim;
    double min_cos = 1.0, max_rel = 0.0;
    for (uint32_t bi = 0u; bi <= max_blocks; ++bi) {
        const VecMetrics vm =
            compare_f32(ref_snaps + size_t(bi) * kSnapElems, snaps.data() + size_t(bi) * kSnapElems, kSnapElems);
        min_cos = std::min(min_cos, vm.cos_sim);
        max_rel = std::max(max_rel, vm.rel_rms);
        if (bi < 6u || bi == 10u || bi == 20u || bi == 30u || bi >= max_blocks - 3u || vm.cos_sim < 0.995) {
            std::printf("  snap[%2u]: cos=%.6f  rel_rms=%.5f  max_abs=%.4f\n", bi, vm.cos_sim, vm.rel_rms, vm.max_abs);
        }
    }
    std::printf("  -> SUMMARY across all %u snaps: min_cos=%.6f, max_rel_rms=%.5f\n", max_blocks + 1u, min_cos, max_rel);
    if (max_blocks < kNumBlocks) {
        return (min_cos >= 0.995) ? 0 : 1;
    }

    const LogitMetrics lm = compare_logits(pf_logits_arr.as_f32(), logits.data(), kVocabSize);
    std::printf("\n=== Prompt-End Logits Parity vs PyTorch Golden (4-chip 480-core silicon) ===\n");
    std::printf("  cos=%.6f  rel_rms=%.5f  max_abs=%.4f  D_KL(ref||dev)=%.6f\n", lm.vec.cos_sim, lm.vec.rel_rms,
                lm.vec.max_abs, lm.kl_ref_dev);
    std::printf("  top1: ref=%u (margin +%.2f)  dev=%u (margin +%.2f)  match=%s  top5_overlap=%u/5\n", lm.top1_ref,
                lm.ref_margin, lm.top1_dev, lm.dev_margin, (lm.top1_ref == lm.top1_dev) ? "PASS" : "DIFF",
                lm.top5_overlap);
    std::printf("  B1R1 last prompt step: host=%.2f ms, dev=%llu cyc (%.2f ms @ %u MHz), eth=%.2f ms\n",
                timing.host_us / 1e3, static_cast<unsigned long long>(timing.device_cycles),
                double(timing.device_cycles) / (double(timing.aiclk_mhz) * 1e3), timing.aiclk_mhz,
                double(timing.eth_cycles) / (double(timing.aiclk_mhz) * 1e3));
    std::printf("  B1R1 stage breakdown : mixer=%.2f ms  ffn=%.2f ms  lmh=%.2f ms  norm=%.2f ms\n",
                double(timing.stage_cycles[0]) / (double(timing.aiclk_mhz) * 1e3),
                double(timing.stage_cycles[1]) / (double(timing.aiclk_mhz) * 1e3),
                double(timing.stage_cycles[2]) / (double(timing.aiclk_mhz) * 1e3),
                double(timing.stage_cycles[3]) / (double(timing.aiclk_mhz) * 1e3));

    // 2. Rollback-safe commit=0 invariance test BEFORE advancing decode!
    bool rollback_pass = true;
    if (test_rollback && max_blocks == kNumBlocks) {
        std::vector<float> l_dry, l_real;
        NcDecodeArgs dry{};
        dry.token_ids = {lm.top1_dev};
        dry.pos_ids = {uint32_t(P)};
        dry.slot_ids = {0u};
        dry.commit = false;
        dry.run_lm_head = true;
        rt.decode_step(dry, &l_dry);
        // Repeat commit=0 with a different bogus token to ensure ZERO state pollution!
        NcDecodeArgs bogus = dry;
        bogus.token_ids = {12345u};
        rt.decode_step(bogus, nullptr);
        // Re-run original token with commit=0 -> MUST be bit-exact identical to l_dry!
        rt.decode_step(dry, &l_real);
        const VecMetrics rm = compare_f32(l_dry.data(), l_real.data(), kVocabSize);
        rollback_pass = (rm.max_abs == 0.0);
        std::printf("\n=== Rollback-Safe commit=0 Dry-Run Check ===\n");
        std::printf("  re-run after bogus commit=0 token: max_abs=%.6e  (%s)\n", rm.max_abs,
                    rollback_pass ? "BIT-EXACT PASS" : "FAIL");
    }

    // 3. Multi-step greedy decode parity vs PyTorch golden
    uint32_t tok_matches = 0u;
    const uint32_t steps = std::min<uint32_t>(decode_steps, uint32_t(D));
    uint32_t cur_tok = lm.top1_dev;
    std::printf("\n=== Multi-Step Greedy Decode Parity (%u steps) ===\n", steps);
    for (uint32_t s = 0u; s < steps; ++s) {
        const uint32_t ref_tok = gen_ids[s];
        const bool ok = (cur_tok == ref_tok);
        if (ok) {
            ++tok_matches;
        }
        std::printf("  step %u: dev_tok=%6u  ref_tok=%6u  [%s]\n", s, cur_tok, ref_tok, ok ? "EXACT" : "DIFF");
        if (s + 1u < steps) {
            NcDecodeArgs a{};
            a.token_ids = {cur_tok};
            a.pos_ids = {uint32_t(P + s)};
            a.slot_ids = {0u};
            a.commit = true;
            a.run_lm_head = true;
            std::vector<float> lstep;
            NcStepTiming st{};
            rt.decode_step(a, &lstep, nullptr, &st);
            const LogitMetrics slm =
                compare_logits(dec_logits_arr.as_f32() + size_t(s) * kVocabSize, lstep.data(), kVocabSize);
            std::printf("          step %u logits vs ref: cos=%.6f D_KL=%.6f host=%.2f ms (dev=%.2f ms)\n", s + 1u,
                        slm.vec.cos_sim, slm.kl_ref_dev, st.host_us / 1e3,
                        double(st.device_cycles) / (double(st.aiclk_mhz) * 1e3));
            cur_tok = slm.top1_dev;
        }
    }

    // 4. Native (B, R) shared-KV verifier parity: B1R2, B1R4, B8R1, B8R2, B8R4 vs sequential B1R1!
    bool br_pass = true;
    if (test_br_verifier && max_blocks == kNumBlocks) {
        std::printf("\n=== Native (B, R) Shared-KV Verifier Parity (B1R2/B1R4/B8R1/B8R2/B8R4 vs B1R1) ===\n");
        const uint32_t test_toks[4] = {prompt_ids[0], prompt_ids[std::min<size_t>(1, P - 1)],
                                       prompt_ids[std::min<size_t>(2, P - 1)], prompt_ids[std::min<size_t>(3, P - 1)]};
        // Ground-truth sequential B1R1 on slot 0 for 4 tokens
        rt.reset_slot(0u);
        std::vector<std::vector<float>> ref_b1r1(4);
        for (uint32_t t = 0u; t < 4u; ++t) {
            NcDecodeArgs a{};
            a.token_ids = {test_toks[t]};
            a.pos_ids = {t};
            a.slot_ids = {0u};
            a.commit = true;
            a.run_lm_head = true;
            rt.decode_step(a, &ref_b1r1[t]);
        }

        auto check_br = [&](uint32_t B, uint32_t R, const char *label) {
            for (uint32_t u = 0u; u < B; ++u) {
                rt.reset_slot(u);
            }
            NcDecodeArgs a{};
            for (uint32_t u = 0u; u < B; ++u) {
                for (uint32_t t = 0u; t < R; ++t) {
                    a.token_ids.push_back(test_toks[t]);
                    a.pos_ids.push_back(t);
                    a.slot_ids.push_back(u);
                }
            }
            a.commit = true;
            a.run_lm_head = true;
            std::vector<float> br_logits;
            NcStepTiming st{};
            rt.decode_step(a, &br_logits, nullptr, &st);
            double worst_cos = 1.0, worst_kl = 0.0;
            uint32_t top1_ok = 0u;
            for (uint32_t u = 0u; u < B; ++u) {
                for (uint32_t t = 0u; t < R; ++t) {
                    const uint32_t row = u * R + t;
                    const LogitMetrics bm =
                        compare_logits(ref_b1r1[t].data(), br_logits.data() + size_t(row) * kVocabSize, kVocabSize);
                    worst_cos = std::min(worst_cos, bm.vec.cos_sim);
                    worst_kl = std::max(worst_kl, bm.kl_ref_dev);
                    if (bm.top1_ref == bm.top1_dev) {
                        ++top1_ok;
                    }
                }
            }
            if (worst_cos < 0.999 || top1_ok != B * R) {
                br_pass = false;
            }
            std::printf("  %-4s (M=%2u) vs B1R1: min_cos=%.6f max_D_KL=%.6f top1=%2u/%2u  host=%7.2f ms  dev=%7.2f ms  "
                        "(eth=%.2f ms)\n",
                        label, B * R, worst_cos, worst_kl, top1_ok, B * R, st.host_us / 1e3,
                        double(st.device_cycles) / (double(st.aiclk_mhz) * 1e3),
                        double(st.eth_cycles) / (double(st.aiclk_mhz) * 1e3));
        };
        check_br(1u, 2u, "B1R2");
        check_br(1u, 4u, "B1R4");
        check_br(8u, 1u, "B8R1");
        check_br(8u, 2u, "B8R2");
        check_br(8u, 4u, "B8R4");
    }

    const bool overall = (lm.vec.cos_sim >= 0.995) && (lm.kl_ref_dev < 0.05) && (lm.top1_ref == lm.top1_dev) &&
                         rollback_pass && br_pass;
    std::printf("\n[nc-verify] OVERALL: %s (cos=%.6f, D_KL=%.6f, greedy=%u/%u, rollback=%s, BR=%s)\n",
                overall ? "PASS" : "FAIL", lm.vec.cos_sim, lm.kl_ref_dev, tok_matches, steps,
                rollback_pass ? "PASS" : "FAIL", br_pass ? "PASS" : "FAIL");
    return overall ? 0 : 1;
}

int run_nc_bench_cli(int argc, char **argv) {
    std::string ttq_path;
    uint32_t iters = 5u;
    uint32_t ctx_len = 0u;
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--ttq" || a == "--model") && i + 1 < argc) {
            ttq_path = argv[++i];
        } else if (a == "--iters" && i + 1 < argc) {
            iters = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--ctx" && i + 1 < argc) {
            ctx_len = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    if (ttq_path.empty()) {
        std::fprintf(stderr, "nc-bench requires --ttq <model.ttq>\n");
        return 2;
    }

    NcRuntime rt;
    rt.load_and_boot(ttq_path, TtFirmwareBackend::silicon);
    const uint32_t ctx_pages = (ctx_len + NC_DSA_PAGE_TOKS - 1u) / NC_DSA_PAGE_TOKS + 1u;
    for (uint32_t u = 0u; u < 8u; ++u) {
        rt.reset_slot(u);
        if (ctx_len > 0u) {
            rt.zero_dsa_pages(u, ctx_pages);
        }
    }

    struct BenchCase {
        const char *name;
        uint32_t B;
        uint32_t R;
    };
    const BenchCase cases[] = {
        {"B1R1", 1u, 1u},
        {"B1R2", 1u, 2u},
        {"B1R4", 1u, 4u},
        {"B8R1", 8u, 1u},
        {"B8R2", 8u, 2u},
        {"B8R4", 8u, 4u},
    };

    std::printf("\n=== 4-Chip Silicon Decode Benchmark (ctx=%u, 4x%zu=%zu cores) ===\n", ctx_len,
                rt.session().grid(0).coords.size(), 4u * rt.session().grid(0).coords.size());
    std::printf("%-6s %4s %9s %9s %9s %9s %9s %9s %9s %9s\n", "Shape", "M", "host_ms", "dev_ms", "tok/s", "mixer_ms",
                "ffn_ms", "lmh_ms", "norm_ms", "eth_ms");

    for (const auto &bc : cases) {
        NcDecodeArgs a{};
        for (uint32_t b = 0u; b < bc.B; ++b) {
            for (uint32_t r = 0u; r < bc.R; ++r) {
                // Diverse real Tekken v15 text tokens (>= 1000, avoiding reserved control IDs 0..999).
                a.token_ids.push_back(1500u + b * 7919u + r * 1733u);
                a.pos_ids.push_back(ctx_len + r);
                a.slot_ids.push_back(b);
            }
        }
        a.commit = false; // keep clean repeatable pos
        a.run_lm_head = true;

        // Warmup
        NcStepTiming st{};
        rt.decode_step(a, nullptr, nullptr, &st);

        std::vector<double> host_ms, dev_ms, mix_ms, ffn_ms, lmh_ms, nrm_ms, eth_ms;
        for (uint32_t it = 0u; it < iters; ++it) {
            rt.decode_step(a, nullptr, nullptr, &st);
            const double mhz = double(st.aiclk_mhz) * 1e3; // cycles per ms
            host_ms.push_back(st.host_us / 1e3);
            dev_ms.push_back(double(st.device_cycles) / mhz);
            mix_ms.push_back(double(st.stage_cycles[0]) / mhz);
            ffn_ms.push_back(double(st.stage_cycles[1]) / mhz);
            lmh_ms.push_back(double(st.stage_cycles[2]) / mhz);
            nrm_ms.push_back(double(st.stage_cycles[3]) / mhz);
            eth_ms.push_back(double(st.eth_cycles) / mhz);
        }
        auto med = [](std::vector<double> &v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2u];
        };
        const double hm = med(host_ms), dm = med(dev_ms);
        const uint32_t M = bc.B * bc.R;
        std::printf("%-6s %4u %9.3f %9.3f %9.1f %9.3f %9.3f %9.3f %9.3f %9.3f\n", bc.name, M, hm, dm,
                    (1000.0 * M) / hm, med(mix_ms), med(ffn_ms), med(lmh_ms), med(nrm_ms), med(eth_ms));
        if (std::getenv("NC_PROFILE") != nullptr) {
            uint64_t p[NC_PROF_SLOTS]{};
            auto &s = const_cast<TtQb2Session &>(rt.session());
            s.read_l1(0u, s.grid(0u).coords[0], NC_PROF_ADDR, reinterpret_cast<uint8_t *>(p), sizeof(p));
            const double mhz = double(st.aiclk_mhz) * 1e3;
            auto ms = [&](uint32_t i) { return double(p[i]) / mhz; };
            std::printf("  [PROF %s] u(M)=%.1f | gdp(mv=%.2f tx=%.2f ar=%.2f) dsa(pre=%.2f idx=%.2f mqa=%.2f wo=%.2f) "
                        "moe(pre=%.2f sh=%.2f p1=%.2f p2=%.2f p3=%.2f) dense=%.2f wr=%.2f ww=%.2f\n",
                        bc.name, double(p[15]) / 28.0, ms(0), ms(1), ms(2), ms(3), ms(4), ms(5), ms(14), ms(6), ms(7),
                        ms(8), ms(9), ms(10), ms(11), ms(12), ms(13));
        }
    }
    return 0;
}

int run_nc_verify_prefill_cli(int argc, char **argv) {
    std::string ttq_path;
    std::vector<std::string> goldens;
    uint32_t chunk_size = NC_PF_MAX_CHUNK;
    uint32_t max_blocks = kNumBlocks;
    uint32_t decode_steps = 4u;
    uint32_t bench_prefill_len = 0u;
    bool bench_128k = false;
    uint32_t bench_seq_len = 0u;
    uint32_t bench_repeats = 1u;
    bool profile_detail = (std::getenv("NC_PROFILE_DETAIL") != nullptr);
    std::string prof_json_path;
    std::string dump_logits_path;
    uint32_t soak_sec = 0u;
    bool skip_goldens = false;
    std::string prompt_jsonl;
    std::string prompt_128k_jsonl;
    bool run_cross_overlay = true;
    bool run_chunk_boundary = true;
    // --- S5B_V2_PREFILL ---
    uint32_t compare_chunk = 0u;
    bool run_sp_sweep = false;
    // --- /S5B_V2_PREFILL ---
    bool run_unit_mqa = false;
    bool run_unit_gdp = false;
    bool run_unit_vec = false;
    std::string sim_lib_path;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--ttq" || a == "--model") && i + 1 < argc) {
            ttq_path = argv[++i];
        } else if (a == "--golden" && i + 1 < argc) {
            goldens.push_back(argv[++i]);
        } else if (a == "--chunk" && i + 1 < argc) {
            chunk_size = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--max-blocks" && i + 1 < argc) {
            max_blocks = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--decode-steps" && i + 1 < argc) {
            decode_steps = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--bench-prefill" && i + 1 < argc) {
            bench_prefill_len = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--bench-128k") {
            bench_128k = true;
        } else if (a == "--bench-seq" && i + 1 < argc) {
            bench_seq_len = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--bench-repeats" && i + 1 < argc) {
            bench_repeats = std::max<uint32_t>(1u, uint32_t(std::strtoul(argv[++i], nullptr, 10)));
        } else if (a == "--profile-detail") {
            profile_detail = true;
        } else if (a == "--prof-json" && i + 1 < argc) {
            prof_json_path = argv[++i];
        } else if (a == "--dump-logits" && i + 1 < argc) {
            dump_logits_path = argv[++i];
        } else if (a == "--soak-sec" && i + 1 < argc) {
            soak_sec = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--no-goldens") {
            skip_goldens = true;
        } else if (a == "--prompt-jsonl" && i + 1 < argc) {
            prompt_jsonl = argv[++i];
        } else if (a == "--prompt-128k-jsonl" && i + 1 < argc) {
            prompt_128k_jsonl = argv[++i];
        } else if (a == "--no-cross-overlay") {
            run_cross_overlay = false;
        } else if (a == "--no-chunk-boundary") {
            run_chunk_boundary = false;
        // --- S5B_V2_PREFILL ---
        } else if (a == "--compare-chunk" && i + 1 < argc) {
            compare_chunk = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--sp-sweep") {
            run_sp_sweep = true;
        // --- /S5B_V2_PREFILL ---
        } else if (a == "--unit-mqa") {
            run_unit_mqa = true;
        } else if (a == "--unit-gdp") {
            run_unit_gdp = true;
        } else if (a == "--unit-vec") {
            run_unit_vec = true;
        } else if (a == "--sim" && i + 1 < argc) {
            sim_lib_path = argv[++i];
        }
    }
    if (run_unit_mqa) {
        TtQb2Session sess;
        sess.open(TtFirmwareBackend::silicon, nullptr, 1u);
        const auto &g = sess.grid(0u);
        const uint32_t root = g.coords[0];
        const uint32_t y0 = g.rows.front(), y1 = g.rows.back();
        std::vector<std::vector<uint32_t>> core_coords(1u);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(1u);
        per_chip_cfgs[0].resize(g.coords.size() * sizeof(NcDecCfg));
        for (size_t ti = 0; ti < g.coords.size(); ++ti) {
            const uint32_t coord = g.coords[ti];
            core_coords[0].push_back(coord);
            NcDecCfg cfg{};
            cfg.chip_rank = 0u;
            cfg.num_chips = 1u;
            cfg.core_rank = uint32_t(ti);
            cfg.num_cores = uint32_t(g.coords.size());
            cfg.my_coord = coord;
            cfg.lead_coord = root;
            cfg.lead_noc1_coord = root;
            cfg.is_silicon = 1u;
            cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
            for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
                cfg.rects[ri][0] = g.col_runs[ri].first;
                cfg.rects[ri][1] = y0;
                cfg.rects[ri][2] = g.col_runs[ri].second;
                cfg.rects[ri][3] = y1;
            }
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, coord >> 6);
                cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
            }
            cfg.grid_rows = uint32_t(g.rows.size());
            cfg.grid_cols = uint32_t(g.cols.size());
            cfg.grid_row = uint32_t(ti) / cfg.grid_cols;
            cfg.grid_col = uint32_t(ti) % cfg.grid_cols;
            for (uint32_t ci = 0u; ci < cfg.grid_cols && ci < 14u; ++ci) {
                cfg.col_x[ci] = uint16_t(g.cols[ci]);
            }
            for (uint32_t ri = 0u; ri < cfg.grid_rows && ri < 10u; ++ri) {
                cfg.row_y[ri] = uint16_t(g.rows[ri]);
            }
            std::memcpy(per_chip_cfgs[0].data() + ti * sizeof(NcDecCfg), &cfg, sizeof(cfg));
        }
        // --- S5B_V2_PREFILL ---
        {
            std::vector<uint8_t> pf_nc_slot(NC_PF_NCRISC_BYTES, 0u);
            std::memcpy(pf_nc_slot.data(), kNcriscNcPfBin, sizeof(kNcriscNcPfBin));
            sess.load_l1_all_cores(0u, NC_PF_NCRISC_ADDR, pf_nc_slot.data(), pf_nc_slot.size());
            std::vector<uint8_t> pf_t0_slot(NC_PF_TRISC0_BYTES, 0u);
            std::memcpy(pf_t0_slot.data(), kTriscNcPf0Bin, sizeof(kTriscNcPf0Bin));
            sess.load_l1_all_cores(0u, NC_PF_TRISC0_ADDR, pf_t0_slot.data(), pf_t0_slot.size());
            std::vector<uint8_t> pf_t1_slot(NC_PF_TRISC1_BYTES, 0u);
            std::memcpy(pf_t1_slot.data(), kTriscNcPf1Bin, sizeof(kTriscNcPf1Bin));
            sess.load_l1_all_cores(0u, NC_PF_TRISC1_ADDR, pf_t1_slot.data(), pf_t1_slot.size());
            std::vector<uint8_t> pf_t2_slot(NC_PF_TRISC2_BYTES, 0u);
            std::memcpy(pf_t2_slot.data(), kTriscNcPf2Bin, sizeof(kTriscNcPf2Bin));
            sess.load_l1_all_cores(0u, NC_PF_TRISC2_ADDR, pf_t2_slot.data(), pf_t2_slot.size());
        }
        sess.fast_boot_image(kBriscNcPfBin, sizeof(kBriscNcPfBin), NC_DEC_SYNC_GO_ADDR, 0x1000u, NC_DEC_CFG_ADDR,
                             sizeof(NcDecCfg), core_coords, per_chip_cfgs, NC_DEC_CMD_ADDR, sizeof(NcDecCmd), 0u,
                             nullptr, 0u);
        // --- END S5B_V2_PREFILL ---
        while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != 0xB0079F00u) {
            usleep(100);
        }
        std::printf("[unit-mqa] 1-chip overlay_prefill booted (%zu cores)!\n", g.coords.size());

        auto f2b = [](float x) -> uint16_t {
            uint32_t u;
            std::memcpy(&u, &x, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            return uint16_t(u >> 16);
        };
        auto b2f = [](uint16_t b) -> float {
            uint32_t u = uint32_t(b) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        };

        uint32_t cmd_seq = 0u;
        auto run_case = [&](const char *name, uint32_t num_blks, uint32_t n_grp, bool mask_last,
                            uint32_t norm_bf16, bool bfp8_first = false, float score_boost = 1.0f,
                            bool all_masked_r0_s0 = false) {
            const uint32_t n_rows = n_grp * 8u;
            std::vector<float> q_rm(n_rows * 256u, 0.0f);
            std::vector<uint16_t> q_bf16(n_rows * 256u, 0u);
            for (uint32_t r = 0u; r < n_rows; ++r) {
                for (uint32_t d = 0u; d < 256u; ++d) {
                    const float base = std::sin(float((r + 1u) * 37u + d * 13u)) * 0.15f * score_boost;
                    const float bias =
                        (((r & 7u) < 4u) ? ((d == 0u) ? 2.5f : 0.0f) : ((d == 1u) ? 2.5f : 0.0f)) * score_boost;
                    q_bf16[r * 256u + d] = f2b(base + bias);
                    q_rm[r * 256u + d] = b2f(q_bf16[r * 256u + d]);
                }
            }
            const float scale = 1.0f / 16.0f;
            std::vector<uint16_t> q_tiled(n_grp * 2048u, 0u);
            for (uint32_t g0 = 0u; g0 < n_grp; ++g0) {
                for (uint32_t f = 0u; f < 16u; ++f) {
                    for (uint32_t r = 0u; r < 8u; ++r) {
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            const float v = q_rm[(g0 * 8u + r) * 256u + f * 16u + c] * scale;
                            q_tiled[(g0 * 16u + f) * 128u + r * 16u + c] = f2b(v);
                        }
                    }
                }
            }

            constexpr uint32_t kKvRingL1 = NC_PF_W_RING_ADDR;
            constexpr uint32_t kQTiledL1 = NC_PF_W_RING_ADDR + 0x13000u;
            constexpr uint32_t kAuxL1 = NC_PF_W_RING_ADDR + 0x15000u;
            constexpr uint32_t kOutL1 = NC_PF_SCRATCH_ADDR;
            sess.write_l1(0u, root, kQTiledL1, q_tiled.data(), q_tiled.size() * 2u);

            std::vector<float> ref_m(n_rows, -1e30f);
            std::vector<float> ref_l(n_rows, 0.0f);
            std::vector<float> ref_acc(n_rows * 256u, 0.0f);
            NcTensixOpDesc d{};
            d.num_blks = num_blks;
            d.n_grp = n_grp;
            d.normalize_bf16 = norm_bf16;
            d.q_l1 = kQTiledL1;
            d.aux_l1 = kAuxL1;
            d.ring_base = kKvRingL1;
            d.ring_stride = 18432u;
            d.mask_off = 16384u;
            d.out_l1 = kOutL1;
            d.w_ready = num_blks;

            auto pack_bfp8_faces = [](const std::vector<float> &rm, std::vector<uint8_t> &out_bfp8,
                                      std::vector<float> &deq_rm) {
                // 16 faces of 16x16 = 256 B exps + 4096 B mants = 4352 B (shared exp per row of 16!)
                out_bfp8.assign(4352u, 0u);
                deq_rm.assign(16u * 256u, 0.0f);
                for (uint32_t f = 0u; f < 16u; ++f) {
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        uint8_t max_e = 0u;
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            uint32_t u;
                            float v = rm[t * 256u + f * 16u + c];
                            std::memcpy(&u, &v, 4);
                            uint8_t e = uint8_t((u >> 23) & 0xFFu);
                            if (e > max_e) {
                                max_e = e;
                            }
                        }
                        out_bfp8[f * 16u + t] = max_e;
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            float v = rm[t * 256u + f * 16u + c];
                            uint32_t u;
                            std::memcpy(&u, &v, 4);
                            uint8_t e = uint8_t((u >> 23) & 0xFFu);
                            uint32_t sg = (u >> 31) & 1u;
                            uint32_t m = 0u;
                            if (e != 0u && max_e != 0u) {
                                uint32_t sig = (1u << 23) | (u & 0x7FFFFFu);
                                uint32_t sh = 17u + uint32_t(max_e - e);
                                if (sh < 31u) {
                                    m = (sig + (1u << (sh - 1u))) >> sh;
                                    if (m > 127u) {
                                        m = 127u;
                                    }
                                }
                            }
                            out_bfp8[256u + f * 256u + t * 16u + c] = m ? uint8_t((sg << 7) | m) : 0u;
                            float dv = (m == 0u || max_e == 0u)
                                           ? 0.0f
                                           : std::ldexp(float(m) * (sg ? -1.0f : 1.0f), int(max_e) - 127 - 6);
                            deq_rm[t * 256u + f * 16u + c] = dv;
                        }
                    }
                }
            };

            for (uint32_t s = 0u; s < num_blks; ++s) {
                std::vector<float> k_rm(16u * 256u, 0.0f), v_rm(16u * 256u, 0.0f);
                std::vector<uint16_t> k_faces(4096u, 0u), v_faces(4096u, 0u);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    for (uint32_t j = 0u; j < 256u; ++j) {
                        float kv = std::cos(float((s + 1u) * 101u + t * 29u + j * 7u)) * 0.2f * score_boost;
                        if (s == 0u && j == 1u && t == 3u) {
                            kv += 3.0f * score_boost;
                        }
                        if (s == 1u && j == 0u && t == 5u) {
                            kv += 4.0f * score_boost;
                        }
                        if (s == 3u && j == 0u && t == 2u) {
                            kv += 6.0f * score_boost;
                        }
                        const float vv = std::sin(float((s + 1u) * 53u + t * 17u + j * 11u)) * 0.5f;
                        const uint16_t kb = f2b(kv), vb = f2b(vv);
                        k_rm[t * 256u + j] = b2f(kb);
                        v_rm[t * 256u + j] = b2f(vb);
                        k_faces[(j >> 4) * 256u + t * 16u + (j & 15u)] = kb;
                        v_faces[(j >> 4) * 256u + t * 16u + (j & 15u)] = vb;
                    }
                }
                const uint32_t saddr = kKvRingL1 + s * 18432u;
                const bool use_bfp8 = (bfp8_first && (num_blks == 1u || s + 1u < num_blks || mask_last));
                // Encode test mode cleanly:
                // bfp8_first=false -> all BF16
                // bfp8_first=true, mask_last=false -> s < num_blks-1 BFP8, last BF16 (or all BFP8 if num_blks==1)
                // bfp8_first=true, mask_last=true -> ALL blocks BFP8 (no mask) if all_masked_r0_s0==true, else s<last BFP8 + last BF16+mask
                const bool actual_bfp8 = all_masked_r0_s0 ? bfp8_first : (bfp8_first && (num_blks == 1u || s + 1u < num_blks));
                (void)use_bfp8;
                if (actual_bfp8) {
                    std::vector<uint8_t> kb8, vb8;
                    std::vector<float> kd, vd;
                    pack_bfp8_faces(k_rm, kb8, kd);
                    pack_bfp8_faces(v_rm, vb8, vd);
                    k_rm = std::move(kd);
                    v_rm = std::move(vd);
                    sess.write_l1(0u, root, saddr, kb8.data(), 4352u);
                    sess.write_l1(0u, root, saddr + 4352u, vb8.data(), 4352u);
                } else {
                    sess.write_l1(0u, root, saddr, k_faces.data(), 8192u);
                    sess.write_l1(0u, root, saddr + 8192u, v_faces.data(), 8192u);
                }
                const bool has_mask = (mask_last && s + 1u == num_blks && !all_masked_r0_s0);
                uint16_t bm[4] = {0x03FFu, 0x07FFu, 0x0FFFu, 0x1FFFu};
                if (has_mask) {
                    std::vector<uint32_t> mf(n_grp * 128u, 0u);
                    for (uint32_t r = 0u; r < n_rows; ++r) {
                        const uint16_t m16 = bm[r >> 2];
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            mf[r * 16u + c] = ((m16 >> c) & 1u) ? 0u : 0xF1800000u;
                        }
                    }
                    sess.write_l1(0u, root, saddr + 16384u, mf.data(), mf.size() * 4u);
                }
                d.slot_flags[s] = (actual_bfp8 ? 0u : 1u) | (has_mask ? 2u : 0u);

                for (uint32_t r = 0u; r < n_rows; ++r) {
                    float scores[16];
                    float mb = -1e30f;
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        if (has_mask && !((bm[r >> 2] >> t) & 1u)) {
                            scores[t] = -1e30f;
                            continue;
                        }
                        float dot = 0.0f;
                        for (uint32_t j = 0u; j < 256u; ++j) {
                            dot += b2f(f2b(q_rm[r * 256u + j] * scale)) * k_rm[t * 256u + j];
                        }
                        scores[t] = dot;
                        if (dot > mb) {
                            mb = dot;
                        }
                    }
                    const float m_new = std::max(ref_m[r], mb);
                    const float alpha = (ref_m[r] < -1e20f) ? 0.0f : std::exp(ref_m[r] - m_new);
                    float sum_p = 0.0f;
                    float pv[256]{};
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        const float p = (scores[t] < -1e20f) ? 0.0f : std::exp(scores[t] - m_new);
                        sum_p += p;
                        for (uint32_t j = 0u; j < 256u; ++j) {
                            pv[j] += p * v_rm[t * 256u + j];
                        }
                    }
                    for (uint32_t j = 0u; j < 256u; ++j) {
                        ref_acc[r * 256u + j] = ref_acc[r * 256u + j] * alpha + pv[j];
                    }
                    ref_l[r] = ref_l[r] * alpha + sum_p;
                    ref_m[r] = m_new;
                }
            }

            sess.write_l1(0u, root, NC_TENSIX_OP_ADDR, &d, sizeof(d));
            NcDecCmd cmd{};
            cmd.go = ++cmd_seq;
            cmd.op = NC_OP_UNIT_TRISC;
            cmd.m_rows = NC_PF_TRISC_DSA_MQA;
            cmd.tok_pos[0] = (score_boost < 0.0f) ? 20000u : 0u; // test streaming w_ready race!
            sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                          sizeof(cmd) - 4u);
            sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
            while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != cmd_seq) {
                usleep(50);
            }

            if (norm_bf16 == 0u) {
                std::vector<float> out((2048u + n_grp * 8192u) / 4u, 0.0f);
                sess.read_l1(0u, root, kOutL1, out.data(), out.size() * 4u);
                const float *m_dev = out.data();
                const float *l_dev = out.data() + 256u;
                const float *acc_dev = out.data() + 512u;
                float max_dm = 0.0f, max_dl = 0.0f, max_da = 0.0f, max_do = 0.0f;
                int worst_r = 0;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    const uint32_t g0 = r >> 3, lr = r & 7u;
                    max_dm = std::max(max_dm, std::fabs(m_dev[r * 16u] - ref_m[r]));
                    max_dl = std::max(max_dl, std::fabs(l_dev[r * 16u] - ref_l[r]));
                    for (uint32_t f = 0u; f < 16u; ++f) {
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            const float dv = acc_dev[(f * n_grp + g0) * 128u + lr * 16u + k];
                            const float rv = ref_acc[r * 256u + f * 16u + k];
                            const float da = std::fabs(dv - rv);
                            const float do0 = std::fabs(dv / l_dev[r * 16u] - rv / ref_l[r]);
                            if (da > max_da) {
                                max_da = da;
                                worst_r = int(r);
                            }
                            max_do = std::max(max_do, do0);
                        }
                    }
                }
                std::printf("  [%s] max|dm|=%.4e max|dl|=%.4e max|dAcc|=%.4e max|dO|=%.4e (worst_r=%d)\n", name, max_dm,
                            max_dl, max_da, max_do, worst_r);
                for (uint32_t r = 0u; r < std::min(n_rows, 8u); ++r) {
                    const uint32_t g0 = r >> 3, lr = r & 7u;
                    const float a0_d = acc_dev[(0u * n_grp + g0) * 128u + lr * 16u + 0u];
                    const float a0_r = ref_acc[r * 256u + 0u];
                    std::printf("    r=%2u: m(d=%.4f r=%.4f) l(d=%.4f r=%.4f) O[0](d=%.4f r=%.4f)\n", r,
                                m_dev[r * 16u], ref_m[r], l_dev[r * 16u], ref_l[r], a0_d / l_dev[r * 16u],
                                a0_r / ref_l[r]);
                }
            } else {
                std::vector<uint16_t> out(n_grp * 2048u, 0u);
                sess.read_l1(0u, root, kOutL1, out.data(), out.size() * 2u);
                float max_do = 0.0f;
                int worst_r = 0, worst_c = 0;
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    const uint32_t g0 = r >> 3, lr = r & 7u;
                    for (uint32_t f = 0u; f < 16u; ++f) {
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            const float dv = b2f(out[(f * n_grp + g0) * 128u + lr * 16u + k]);
                            const float rv = ref_acc[r * 256u + f * 16u + k] / ref_l[r];
                            const float d0 = std::fabs(dv - rv);
                            if (d0 > max_do) {
                                max_do = d0;
                                worst_r = int(r);
                                worst_c = int(f * 16u + k);
                            }
                        }
                    }
                }
                std::printf("  [%s] norm_bf16=1 max|dO|=%.4e (worst r=%d c=%d)\n", name, max_do, worst_r, worst_c);
            }
        };

        // Constant-K diagnostic: K = 1.0f everywhere (all exps=127, all mants=64), V = 1.0f!
        {
            constexpr uint32_t kKvRingL1 = NC_PF_W_RING_ADDR;
            constexpr uint32_t kQTiledL1 = NC_PF_W_RING_ADDR + 0x13000u;
            constexpr uint32_t kAuxL1 = NC_PF_W_RING_ADDR + 0x15000u;
            constexpr uint32_t kOutL1 = NC_PF_SCRATCH_ADDR;
            std::vector<uint16_t> q_tiled(2048u, f2b(1.0f / 16.0f)); // sum over 256 dims = 16.0f!
            std::vector<uint8_t> kv_bfp8(8704u, 0u);
            for (uint32_t i = 0u; i < 256u; ++i) {
                kv_bfp8[i] = 127u;         // K exps = 127
                kv_bfp8[4352u + i] = 127u; // V exps = 127
            }
            for (uint32_t i = 256u; i < 4352u; ++i) {
                kv_bfp8[i] = 64u;         // K mants = +1.0
                kv_bfp8[4352u + i] = 64u; // V mants = +1.0
            }
            // Write distinct marker at slot_base - 16 to see if header is read!
            std::vector<uint8_t> hdr(16u, 0x7Eu);
            sess.write_l1(0u, root, kKvRingL1 - 16u, hdr.data(), 16u);
            sess.write_l1(0u, root, kKvRingL1, kv_bfp8.data(), 8704u);
            sess.write_l1(0u, root, kQTiledL1, q_tiled.data(), 4096u);
            NcTensixOpDesc d{};
            d.num_blks = 1u;
            d.n_grp = 1u;
            d.normalize_bf16 = 0u;
            d.q_l1 = kQTiledL1;
            d.aux_l1 = kAuxL1;
            d.ring_base = kKvRingL1;
            d.ring_stride = 18432u;
            d.mask_off = 16384u;
            d.out_l1 = kOutL1;
            d.w_ready = 1u;
            d.slot_flags[0] = 0u; // BFP8, no mask
            sess.write_l1(0u, root, NC_TENSIX_OP_ADDR, &d, sizeof(d));
            NcDecCmd cmd{};
            cmd.go = ++cmd_seq;
            cmd.op = NC_OP_UNIT_TRISC;
            cmd.m_rows = NC_PF_TRISC_DSA_MQA;
            sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                          sizeof(cmd) - 4u);
            sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
            while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != cmd_seq) {
                usleep(50);
            }
            std::vector<float> out(2560u, 0.0f);
            sess.read_l1(0u, root, kOutL1, out.data(), out.size() * 4u);
            std::printf("  [CONST_1.0_BFP8] expected m=16.0 l=16.0 O=1.0 | got r0: m=%.6e l=%.6e O[0]=%.6e O[1]=%.6e\n",
                        out[0], out[256], out[512] / out[256], out[513] / out[256]);
            // Now test with K exps = 128 for face 0 only, 127 for faces 1..15!
            for (uint32_t t = 0u; t < 16u; ++t) {
                kv_bfp8[t] = 128u; // face 0 exps = 128 (+16 -> total 17.0!)
            }
            sess.write_l1(0u, root, kKvRingL1, kv_bfp8.data(), 8704u);
            cmd.go = ++cmd_seq;
            sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                          sizeof(cmd) - 4u);
            sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
            while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != cmd_seq) {
                usleep(50);
            }
            sess.read_l1(0u, root, kOutL1, out.data(), out.size() * 4u);
            std::printf("  [CONST_F0_128_BFP8] expected m=17.0 | got r0: m=%.6e l=%.6e O[0]=%.6e\n", out[0], out[256],
                        out[512] / out[256]);
            // Now test with K mants = 0x80 | 64 (-1.0f -> byte 0xC0 = 192!)
            for (uint32_t i = 0u; i < 256u; ++i) {
                kv_bfp8[i] = 127u;
            }
            for (uint32_t i = 256u; i < 4352u; ++i) {
                kv_bfp8[i] = 0xC0u; // -1.0f (mant byte = 192!)
            }
            sess.write_l1(0u, root, kKvRingL1, kv_bfp8.data(), 8704u);
            cmd.go = ++cmd_seq;
            sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                          sizeof(cmd) - 4u);
            sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
            while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != cmd_seq) {
                usleep(50);
            }
            sess.read_l1(0u, root, kOutL1, out.data(), out.size() * 4u);
            std::printf("  [CONST_-1.0_BFP8] expected m=-16.0 | got r0: m=%.6e l=%.6e O[0]=%.6e\n", out[0], out[256],
                        out[512] / out[256]);
        }

        run_case("blk4_bfp8_bf16_msk_g2_f32", 4u, 2u, true, 0u, true, 1.0f, false);
        run_case("blk4_bfp8_bf16_msk_g2_bf16", 4u, 2u, true, 1u, true, 1.0f, false);
        run_case("blk4_large_g2_f32", 4u, 2u, true, 0u, true, 5.0f, false);
        run_case("blk4_large_g2_bf16", 4u, 2u, true, 1u, true, 5.0f, false);
        run_case("blk4_neg_g2_f32", 4u, 2u, true, 0u, true, -3.0f, false);
        run_case("blk4_neg_g2_bf16", 4u, 2u, true, 1u, true, -3.0f, false);

        // Unit test 2: 3-TRISC SFPU LayerNorm(3072) + weights_proj[4, 3072] (NC_PF_TRISC_DSA_LN_WPROJ)
        {
            constexpr uint32_t kLnDim = 3072u;
            std::vector<uint16_t> x_bf16(kLnDim), wp_bf16(4u * kLnDim);
            std::vector<float> nw(kLnDim), nb(kLnDim);
            uint32_t rng = 0x55AA1234u;
            auto rf = [&](float s) -> float {
                rng = rng * 1664525u + 1013904223u;
                return (float(int32_t(rng >> 8) - 8388608) / 8388608.0f) * s;
            };
            for (uint32_t i = 0u; i < kLnDim; ++i) {
                x_bf16[i] = nc_math::f32_to_bf16(rf(4.0f) + 0.5f);
                nw[i] = rf(2.0f) + 1.0f;
                nb[i] = rf(0.5f);
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const float v = rf(0.3f);
                    wp_bf16[h * kLnDim + i] = nc_math::f32_to_bf16((h < 2u) ? -v : v);
                }
            }
            const uint32_t l_xm = NC_PF_SCRATCH_ADDR + 0x0000u;
            const uint32_t l_qw = NC_PF_SCRATCH_ADDR + 0x2000u;
            const uint32_t l_qb = NC_PF_SCRATCH_ADDR + 0x5000u;
            const uint32_t l_wp = NC_PF_SCRATCH_ADDR + 0x8000u;
            const uint32_t l_out = NC_PF_SCRATCH_ADDR + 0xE000u;
            const uint32_t l_wout = NC_PF_SCRATCH_ADDR + 0x10000u;
            const uint32_t l_aux = NC_PF_SCRATCH_ADDR + 0x10200u;
            sess.write_l1(0u, root, l_xm, x_bf16.data(), kLnDim * 2u);
            sess.write_l1(0u, root, l_qw, nw.data(), kLnDim * 4u);
            sess.write_l1(0u, root, l_qb, nb.data(), kLnDim * 4u);
            sess.write_l1(0u, root, l_wp, wp_bf16.data(), 4u * kLnDim * 2u);
            NcTensixOpDesc d{};
            d.ln_x_l1 = l_xm;
            d.ln_w_l1 = l_qw;
            d.ln_b_l1 = l_qb;
            d.ln_wp_l1 = l_wp;
            d.ln_wout_l1 = l_wout;
            d.aux_l1 = l_aux;
            d.out_l1 = l_out;
            d.ln_dim = kLnDim;
            d.ln_scale_bits = 0x3D3504F3u;
            sess.write_l1(0u, root, NC_TENSIX_OP_ADDR, &d, sizeof(d));
            for (uint32_t rep = 0u; rep < 2u; ++rep) {
                NcDecCmd cmd{};
                cmd.go = ++cmd_seq;
                cmd.op = NC_OP_UNIT_TRISC;
                cmd.m_rows = NC_PF_TRISC_DSA_LN_WPROJ;
                sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                              sizeof(cmd) - 4u);
                sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
                while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != cmd_seq) {
                    usleep(50);
                }
                if (rep == 0u) {
                    float w0[64]{};
                    sess.read_l1(0u, root, l_wout, w0, sizeof(w0));
                    std::printf("  [LN_WPROJ rep=0] h0=%.6f h1=%.6f h2=%.6f h3=%.6f\n", w0[0], w0[16], w0[32], w0[48]);
                }
            }
            std::vector<uint16_t> out_bf16(kLnDim);
            float wout[64]{}, aux_sc[16]{};
            sess.read_l1(0u, root, l_out, out_bf16.data(), kLnDim * 2u);
            sess.read_l1(0u, root, l_wout, wout, sizeof(wout));
            sess.read_l1(0u, root, l_aux, aux_sc, sizeof(aux_sc));
            std::printf("  [LN_WPROJ aux var_eps] dev=%.6f (0x%08x)\n", aux_sc[0], nc_math::f2u(aux_sc[0]));
            double mean = 0.0;
            for (uint32_t i = 0u; i < kLnDim; ++i) {
                mean += double(nc_math::bf16_to_f32(x_bf16[i]));
            }
            mean /= double(kLnDim);
            double var = 0.0;
            for (uint32_t i = 0u; i < kLnDim; ++i) {
                const double dv = double(nc_math::bf16_to_f32(x_bf16[i])) - mean;
                var += dv * dv;
            }
            const double inv = 1.0 / std::sqrt(var / double(kLnDim) + 1e-6);
            double max_dy = 0.0;
            uint32_t wy = 0u;
            for (uint32_t i = 0u; i < kLnDim; ++i) {
                const double ry = (double(nc_math::bf16_to_f32(x_bf16[i])) - mean) * inv * double(nw[i]) + double(nb[i]);
                const double dy = std::fabs(double(nc_math::bf16_to_f32(out_bf16[i])) - ry);
                if (dy > max_dy) {
                    max_dy = dy;
                    wy = i;
                }
            }
            double max_dw = 0.0;
            for (uint32_t h = 0u; h < 4u; ++h) {
                double s = 0.0;
                for (uint32_t i = 0u; i < kLnDim; ++i) {
                    s += double(nc_math::bf16_to_f32(x_bf16[i])) * double(nc_math::bf16_to_f32(wp_bf16[h * kLnDim + i]));
                }
                const double rw = s * 0.04419417382;
                const double dw = std::fabs(double(wout[h * 16u]) - rw);
                max_dw = std::max(max_dw, dw);
                std::printf("  [LN_WPROJ h=%u] dev=%.6f (0x%08x) ref=%.6f diff=%.3e | [0..3]=%.4f %.4f %.4f %.4f\n",
                            h, wout[h * 16u], nc_math::f2u(wout[h * 16u]), rw, dw,
                            wout[h * 16u + 0], wout[h * 16u + 1], wout[h * 16u + 2], wout[h * 16u + 3]);
            }
            std::printf("  [LN_WPROJ dim=3072] ref_mean=%.6f ref_var=%.6f max|dY|=%.4e (worst i=%u: dev=%.5f ref=%.5f) max|dW|=%.4e\n",
                        mean, var / double(kLnDim) + 1e-6, max_dy, wy, nc_math::bf16_to_f32(out_bf16[wy]),
                        (nc_math::bf16_to_f32(x_bf16[wy]) - float(mean)) * float(inv) * nw[wy] + nb[wy], max_dw);
            for (uint32_t i = 0u; i < 16u; ++i) {
                const float ry = (nc_math::bf16_to_f32(x_bf16[i]) - float(mean)) * float(inv) * nw[i] + nb[i];
                std::printf("    i=%2u: dev=%+.5f ref=%+.5f\n", i, nc_math::bf16_to_f32(out_bf16[i]), ry);
            }
        }

        // Unit test 3: 3-TRISC Streaming Lightning Indexer (NC_PF_TRISC_DSA_IDX: 3 BFP8 + 1 BF16, n_grp=2)
        {
            constexpr uint32_t kBlks = 4u, kGrp = 2u;
            std::vector<uint16_t> q_rm(16u * 128u), q_tiled(16u * 128u);
            std::vector<float> w_bcast(16u * 16u, 0.0f);
            std::vector<std::vector<uint16_t>> k_rm(kBlks, std::vector<uint16_t>(16u * 128u));
            std::vector<std::vector<float>> k_f32(kBlks, std::vector<float>(16u * 128u));
            uint32_t rng = 0xCAFEBABEu;
            auto rf = [&](float s) -> float {
                rng = rng * 1664525u + 1013904223u;
                return (float(int32_t(rng >> 8) - 8388608) / 8388608.0f) * s;
            };
            for (uint32_t i = 0u; i < 16u * 128u; ++i) {
                q_rm[i] = nc_math::f32_to_bf16(rf(1.5f));
            }
            for (uint32_t r = 0u; r < 16u; ++r) {
                const float wr = rf(0.8f);
                for (uint32_t c = 0u; c < 16u; ++c) {
                    w_bcast[r * 16u + c] = wr;
                }
            }
            nc_dsa_util::tile_q_bf16(q_rm.data(), 16u, 128u, false, q_tiled.data());
            const uint32_t l_ring = NC_PF_W_RING_ADDR;
            const uint32_t l_q = NC_PF_W_RING_ADDR + 0x13000u;
            const uint32_t l_aux = NC_PF_W_RING_ADDR + 0x15000u;
            const uint32_t l_out = NC_PF_SCRATCH_ADDR;
            sess.write_l1(0u, root, l_q, q_tiled.data(), 4096u);
            sess.write_l1(0u, root, l_aux, w_bcast.data(), 1024u);
            NcTensixOpDesc d{};
            d.num_blks = kBlks;
            d.n_grp = kGrp;
            d.q_l1 = l_q;
            d.aux_l1 = l_aux;
            d.ring_base = l_ring;
            d.ring_stride = 4096u;
            d.out_l1 = l_out;
            d.out_stride = 256u;
            d.w_ready = kBlks;
            for (uint32_t s = 0u; s < kBlks; ++s) {
                for (uint32_t i = 0u; i < 16u * 128u; ++i) {
                    k_rm[s][i] = nc_math::f32_to_bf16(rf(1.5f));
                }
                const bool is_bf16 = (s == kBlks - 1u);
                d.slot_flags[s] = is_bf16 ? 1u : 0u;
                if (is_bf16) {
                    std::vector<uint16_t> kf(16u * 128u);
                    nc_dsa_util::repack_bf16_16row_to_faces(k_rm[s].data(), 128u, kf.data());
                    sess.write_l1(0u, root, l_ring + s * 4096u, kf.data(), 4096u);
                    for (uint32_t i = 0u; i < 16u * 128u; ++i) {
                        k_f32[s][i] = nc_math::bf16_to_f32(k_rm[s][i]);
                    }
                } else {
                    std::vector<uint8_t> bfp8(2176u, 0u);
                    for (uint32_t f = 0u; f < 8u; ++f) {
                        for (uint32_t t = 0u; t < 16u; ++t) {
                            uint8_t ex = 0u;
                            uint8_t *dat = bfp8.data() + 128u + (f * 16u + t) * 16u;
                            nc_math::pack_bfp8_section_bf16_int(k_rm[s].data() + t * 128u + f * 16u, &ex, dat);
                            bfp8[f * 16u + t] = ex;
                            nc_math::unpack_bfp8_section_dev(ex, dat, k_f32[s].data() + t * 128u + f * 16u);
                        }
                    }
                    sess.write_l1(0u, root, l_ring + s * 4096u, bfp8.data(), 2176u);
                }
            }
            sess.write_l1(0u, root, NC_TENSIX_OP_ADDR, &d, sizeof(d));
            NcDecCmd cmd{};
            cmd.go = ++cmd_seq;
            cmd.op = NC_OP_UNIT_TRISC;
            cmd.m_rows = NC_PF_TRISC_DSA_IDX;
            sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                          sizeof(cmd) - 4u);
            sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
            while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != cmd_seq) {
                usleep(50);
            }
            std::vector<float> out(kBlks * 64u, 0.0f);
            sess.read_l1(0u, root, l_out, out.data(), out.size() * 4u);
            double max_ds = 0.0;
            uint32_t ws = 0u, wq = 0u, wk = 0u;
            for (uint32_t s = 0u; s < kBlks; ++s) {
                for (uint32_t q = 0u; q < 4u; ++q) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        double ref = 0.0;
                        for (uint32_t h = 0u; h < 4u; ++h) {
                            double dot = 0.0;
                            for (uint32_t j = 0u; j < 128u; ++j) {
                                dot += double(nc_math::bf16_to_f32(q_rm[(q * 4u + h) * 128u + j])) *
                                       double(k_f32[s][k * 128u + j]);
                            }
                            if (dot > 0.0) {
                                ref += dot * double(w_bcast[(q * 4u + h) * 16u]);
                            }
                        }
                        const double got = double(out[s * 64u + q * 16u + k]);
                        const double ds = std::fabs(got - ref);
                        if (ds > max_ds) {
                            max_ds = ds;
                            ws = s;
                            wq = q;
                            wk = k;
                        }
                    }
                }
            }
            std::printf("  [DSA_IDX 4blks g=2] max|dScore|=%.4e (worst s=%u q=%u k=%u: dev=%.5f)\n",
                        max_ds, ws, wq, wk, out[ws * 64u + wq * 16u + wk]);
        }

        // Test n_grp=2 vs n_grp=1 exact equivalence (B1R4 vs B1R1 repro!) + norm_bf16=0 vs 1 on large S/V!
        {
            constexpr uint32_t kKvRingL1 = NC_PF_W_RING_ADDR;
            constexpr uint32_t kQTiledL1 = NC_PF_W_RING_ADDR + 0x13000u;
            constexpr uint32_t kAuxL1 = NC_PF_W_RING_ADDR + 0x15000u;
            constexpr uint32_t kOutL1 = NC_PF_SCRATCH_ADDR;
            std::vector<uint16_t> q_rm(16u * 256u, 0u);
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t j = 0u; j < 256u; ++j) {
                    q_rm[r * 256u + j] = f2b(std::sin(float((r + 1u) * 19u + j * 11u)) * 3.5f);
                }
            }
            std::vector<uint16_t> k_rm(16u * 256u, 0u), v_rm(16u * 256u, 0u);
            for (uint32_t t = 0u; t < 16u; ++t) {
                for (uint32_t j = 0u; j < 256u; ++j) {
                    k_rm[t * 256u + j] = f2b(std::cos(float((t + 1u) * 31u + j * 7u)) * 3.5f);
                    v_rm[t * 256u + j] = f2b(std::sin(float((t + 1u) * 23u + j * 13u)) * 5.0f);
                }
            }
            std::vector<uint16_t> k_f(4096u, 0u), v_f(4096u, 0u);
            nc_dsa_util::repack_bf16_16row_to_faces(k_rm.data(), 256u, k_f.data());
            nc_dsa_util::repack_bf16_16row_to_faces(v_rm.data(), 256u, v_f.data());
            const uint16_t bm4[4] = {0x0001u, 0x0003u, 0x0007u, 0x000Fu};
            std::vector<uint32_t> mask_g2(16u * 16u, 0u);
            nc_dsa_util::fill_mask_f32(4u, 2u, bm4, mask_g2.data());
            std::vector<uint16_t> qt_g2(4096u, 0u);
            nc_dsa_util::tile_q_bf16(q_rm.data(), 16u, 256u, true, qt_g2.data());
            sess.write_l1(0u, root, kKvRingL1, k_f.data(), 8192u);
            sess.write_l1(0u, root, kKvRingL1 + 8192u, v_f.data(), 8192u);
            sess.write_l1(0u, root, kKvRingL1 + 16384u, mask_g2.data(), 1024u);
            sess.write_l1(0u, root, kQTiledL1, qt_g2.data(), 8192u);
            auto exec_mqa = [&](uint32_t ng, uint32_t nbf) {
                NcTensixOpDesc d{};
                d.num_blks = 1u;
                d.n_grp = ng;
                d.normalize_bf16 = nbf;
                d.q_l1 = kQTiledL1;
                d.aux_l1 = kAuxL1;
                d.ring_base = kKvRingL1;
                d.ring_stride = 18432u;
                d.mask_off = 16384u;
                d.out_l1 = kOutL1;
                d.w_ready = 1u;
                d.slot_flags[0] = 1u | 2u;
                sess.write_l1(0u, root, NC_TENSIX_OP_ADDR, &d, sizeof(d));
                NcDecCmd c0{};
                c0.go = ++cmd_seq;
                c0.op = NC_OP_UNIT_TRISC;
                c0.m_rows = NC_PF_TRISC_DSA_MQA;
                sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&c0) + 4u,
                              sizeof(c0) - 4u);
                sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
                while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != cmd_seq) {
                    usleep(50);
                }
            };
            exec_mqa(2u, 0u);
            std::vector<float> out_g2(4608u, 0.0f);
            sess.read_l1(0u, root, kOutL1, out_g2.data(), out_g2.size() * 4u);
            exec_mqa(2u, 1u);
            std::vector<uint16_t> out_g2_bf(4096u, 0u);
            sess.read_l1(0u, root, kOutL1, out_g2_bf.data(), out_g2_bf.size() * 2u);
            // Run g=1 for rows 8..15 (tokens 2..3)
            std::vector<uint16_t> qt_g1(2048u, 0u);
            nc_dsa_util::tile_q_bf16(q_rm.data() + 8u * 256u, 8u, 256u, true, qt_g1.data());
            const uint16_t bm2[2] = {0x0007u, 0x000Fu};
            std::vector<uint32_t> mask_g1(8u * 16u, 0u);
            nc_dsa_util::fill_mask_f32(2u, 1u, bm2, mask_g1.data());
            sess.write_l1(0u, root, kQTiledL1, qt_g1.data(), 4096u);
            sess.write_l1(0u, root, kKvRingL1 + 16384u, mask_g1.data(), 512u);
            exec_mqa(1u, 0u);
            std::vector<float> out_g1(2560u, 0.0f);
            sess.read_l1(0u, root, kOutL1, out_g1.data(), out_g1.size() * 4u);
            float max_g2_vs_g1 = 0.0f, max_nbf_vs_f32 = 0.0f;
            int wr1 = 0, wf1 = 0;
            for (uint32_t r = 0u; r < 8u; ++r) {
                const float l2 = out_g2[256u + (8u + r) * 16u];
                const float l1 = out_g1[256u + r * 16u];
                for (uint32_t f = 0u; f < 16u; ++f) {
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const float v2 = out_g2[512u + (f * 2u + 1u) * 128u + r * 16u + k] / l2;
                        const float v1 = out_g1[512u + f * 128u + r * 16u + k] / l1;
                        const float vb = b2f(out_g2_bf[(f * 2u + 1u) * 128u + r * 16u + k]);
                        const float d12 = std::fabs(v2 - v1);
                        if (d12 > max_g2_vs_g1) {
                            max_g2_vs_g1 = d12;
                            wr1 = int(r);
                            wf1 = int(f);
                        }
                        max_nbf_vs_f32 = std::max(max_nbf_vs_f32, std::fabs(vb - b2f(f2b(v2))));
                    }
                }
            }
            std::printf("  [G2_vs_G1 rows8..15] max|dO|=%.4e (wr=%d wf=%d) | [norm_bf16=1 vs 0] max|dBF16|=%.4e\n",
                        max_g2_vs_g1, wr1, wf1, max_nbf_vs_f32);
        }

        NcDecCmd stop{};
        stop.go = ++cmd_seq;
        stop.op = NC_OP_STOP;
        sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&stop) + 4u, sizeof(stop) - 4u);
        sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
        while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != cmd_seq) {
            usleep(50);
        }
        if (!run_unit_gdp && !run_unit_vec) {
            return 0;
        }
    }
    if (run_unit_gdp || run_unit_vec) {
        TtQb2Session sess;
        const bool use_sim = !sim_lib_path.empty();
        sess.open(use_sim ? TtFirmwareBackend::sim : TtFirmwareBackend::silicon,
                  use_sim ? sim_lib_path.c_str() : nullptr, 1u);
        const auto &g = sess.grid(0u);
        const uint32_t root = g.coords[0];
        const uint32_t y0 = g.rows.front(), y1 = g.rows.back();
        std::vector<std::vector<uint32_t>> core_coords(1u);
        std::vector<std::vector<uint8_t>> per_chip_cfgs(1u);
        per_chip_cfgs[0].resize(g.coords.size() * sizeof(NcDecCfg));
        for (size_t ti = 0; ti < g.coords.size(); ++ti) {
            const uint32_t coord = g.coords[ti];
            core_coords[0].push_back(coord);
            NcDecCfg cfg{};
            cfg.chip_rank = 0u;
            cfg.num_chips = 1u;
            cfg.core_rank = uint32_t(ti);
            cfg.num_cores = uint32_t(g.coords.size());
            cfg.my_coord = coord;
            cfg.lead_coord = root;
            cfg.lead_noc1_coord = root;
            cfg.is_silicon = use_sim ? 0u : 1u;
            cfg.num_rects = uint32_t(std::min<size_t>(g.col_runs.size(), 4u));
            for (uint32_t ri = 0u; ri < cfg.num_rects; ++ri) {
                cfg.rects[ri][0] = g.col_runs[ri].first;
                cfg.rects[ri][1] = y0;
                cfg.rects[ri][2] = g.col_runs[ri].second;
                cfg.rects[ri][3] = y1;
            }
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                cfg.dram_noc0[ch] = TtQb2Session::dram_noc0_coord(ch, coord >> 6);
                cfg.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
            }
            cfg.grid_rows = uint32_t(g.rows.size());
            cfg.grid_cols = uint32_t(g.cols.size());
            cfg.grid_row = uint32_t(ti) / cfg.grid_cols;
            cfg.grid_col = uint32_t(ti) % cfg.grid_cols;
            for (uint32_t ci = 0u; ci < cfg.grid_cols && ci < 14u; ++ci) {
                cfg.col_x[ci] = uint16_t(g.cols[ci]);
            }
            for (uint32_t ri = 0u; ri < cfg.grid_rows && ri < 10u; ++ri) {
                cfg.row_y[ri] = uint16_t(g.rows[ri]);
            }
            std::memcpy(per_chip_cfgs[0].data() + ti * sizeof(NcDecCfg), &cfg, sizeof(cfg));
        }
        // --- S5B_V2_PREFILL ---
        {
            std::vector<uint8_t> pf_nc_slot(NC_PF_NCRISC_BYTES, 0u);
            std::memcpy(pf_nc_slot.data(), kNcriscNcPfBin, sizeof(kNcriscNcPfBin));
            sess.load_l1_all_cores(0u, NC_PF_NCRISC_ADDR, pf_nc_slot.data(), pf_nc_slot.size());
            std::vector<uint8_t> pf_t0_slot(NC_PF_TRISC0_BYTES, 0u);
            std::memcpy(pf_t0_slot.data(), kTriscNcPf0Bin, sizeof(kTriscNcPf0Bin));
            sess.load_l1_all_cores(0u, NC_PF_TRISC0_ADDR, pf_t0_slot.data(), pf_t0_slot.size());
            std::vector<uint8_t> pf_t1_slot(NC_PF_TRISC1_BYTES, 0u);
            std::memcpy(pf_t1_slot.data(), kTriscNcPf1Bin, sizeof(kTriscNcPf1Bin));
            sess.load_l1_all_cores(0u, NC_PF_TRISC1_ADDR, pf_t1_slot.data(), pf_t1_slot.size());
            std::vector<uint8_t> pf_t2_slot(NC_PF_TRISC2_BYTES, 0u);
            std::memcpy(pf_t2_slot.data(), kTriscNcPf2Bin, sizeof(kTriscNcPf2Bin));
            sess.load_l1_all_cores(0u, NC_PF_TRISC2_ADDR, pf_t2_slot.data(), pf_t2_slot.size());
        }
        sess.fast_boot_image(kBriscNcPfBin, sizeof(kBriscNcPfBin), NC_DEC_SYNC_GO_ADDR, 0x1000u, NC_DEC_CFG_ADDR,
                             sizeof(NcDecCfg), core_coords, per_chip_cfgs, NC_DEC_CMD_ADDR, sizeof(NcDecCmd), 0u,
                             nullptr, 0u);
        // --- END S5B_V2_PREFILL ---
        auto wait_done = [&](uint32_t expected) {
            while (sess.read_l1_u32(0u, root, NC_DEC_CMD_ADDR + uint32_t(offsetof(NcDecCmd, done))) != expected) {
                if (use_sim) {
                    sess.sim_clock(5000u);
                } else {
                    usleep(50);
                }
            }
        };
        wait_done(0xB0079F00u);
        uint32_t cmd_seq = 0u;
        bool unit_all_ok = true;

        if (run_unit_gdp) {
        std::printf("[unit-gdp] 1-chip overlay_prefill booted (%zu cores, backend=%s)!\n", g.coords.size(),
                    use_sim ? "ttsim" : "silicon");

        auto exec_gdp = [&](uint32_t trisc_cmd, const NcGdpOpDesc &desc) {
            sess.write_l1(0u, root, NC_GDP_OP_ADDR, &desc, sizeof(desc));
            NcDecCmd cmd{};
            cmd.go = ++cmd_seq;
            cmd.op = NC_OP_UNIT_TRISC;
            cmd.m_rows = trisc_cmd;
            sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                          sizeof(cmd) - 4u);
            sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
            wait_done(cmd_seq);
        };

        uint32_t rng = 0x13572468u;
        auto rf = [&](float s) -> float {
            rng = rng * 1664525u + 1013904223u;
            return (float(int32_t(rng >> 8) - 8388608) / 8388608.0f) * s;
        };
        auto f2b = [](float x) -> uint16_t { return nc_math::f32_to_bf16(x); };
        auto b2f = [](uint16_t b) -> float { return nc_math::bf16_to_f32(b); };
        auto ref_sigmoid = [](double x) -> double {
            return (x >= 0.0) ? (1.0 / (1.0 + std::exp(-x))) : (std::exp(x) / (1.0 + std::exp(x)));
        };
        auto ref_silu = [&](double x) -> double { return x * ref_sigmoid(x); };
        auto ref_softplus = [](double x) -> double {
            return (x > 30.0) ? x : ((x < -30.0) ? std::exp(x) : std::log1p(std::exp(x)));
        };

        bool all_ok = true;

        // 1. GDP_DB (opcode 20): Exact HiFi4 BF16xBF16 FPU MVMUL -> FP32 (row1=1 & row1=0, 2 strips, K=3072)
        for (uint32_t tc = 0u; tc < 2u; ++tc) {
            const bool row1 = (tc == 0u);
            const uint32_t m_rows = row1 ? 1u : 16u;
            const uint32_t n_grp = row1 ? 1u : 2u;
            constexpr uint32_t kK = NC_DIM;
            constexpr uint32_t kTiles = kK >> 4;
            std::vector<uint16_t> w_rm(24u * kK, 0u);
            std::vector<uint16_t> w_strips(2u * kTiles * 256u, 0u);
            for (uint32_t r = 0u; r < 24u; ++r) {
                const uint32_t strip = r >> 4;
                const uint32_t lr = r & 15u;
                for (uint32_t k = 0u; k < kK; ++k) {
                    const uint16_t v = f2b(rf(0.5f));
                    w_rm[r * kK + k] = v;
                    w_strips[(strip * kTiles + (k >> 4)) * 256u + lr * 16u + (k & 15u)] = v;
                }
            }
            std::vector<uint16_t> x_rm(m_rows * kK, 0u);
            std::vector<uint16_t> x_tiled(row1 ? kK : (n_grp * kTiles * 128u), 0u);
            for (uint32_t m = 0u; m < m_rows; ++m) {
                for (uint32_t k = 0u; k < kK; ++k) {
                    const uint16_t v = f2b(rf(0.8f));
                    x_rm[m * kK + k] = v;
                    if (row1) {
                        x_tiled[k] = v;
                    } else {
                        const uint32_t g0 = m >> 3;
                        const uint32_t lr = m & 7u;
                        x_tiled[(g0 * kTiles + (k >> 4)) * 128u + lr * 16u + (k & 15u)] = v;
                    }
                }
            }
            const uint32_t l_w = NC_PF_SCRATCH_ADDR + 0x00000u; // 192 KiB
            const uint32_t l_x = NC_PF_SCRATCH_ADDR + 0x30000u; // <= 96 KiB
            const uint32_t l_o = NC_PF_SCRATCH_ADDR + 0x50000u; // <= 2 KiB
            sess.write_l1(0u, root, l_w, w_strips.data(), w_strips.size() * 2u);
            sess.write_l1(0u, root, l_x, x_tiled.data(), x_tiled.size() * 2u);

            NcGdpOpDesc d{};
            d.p0 = kTiles;
            d.p1 = n_grp;
            d.p2 = row1 ? 1u : 0u;
            d.p3 = 2u;
            d.addr0 = l_w;
            d.addr1 = l_x;
            d.addr2 = l_o;
            exec_gdp(NC_PF_TRISC_GDP_DB, d);

            std::vector<float> got(2u * n_grp * 128u, 0.0f);
            sess.read_l1(0u, root, l_o, got.data(), got.size() * 4u);
            double max_e = 0.0, num = 0.0, den = 0.0;
            for (uint32_t r = 0u; r < 24u; ++r) {
                const uint32_t strip = r >> 4;
                const uint32_t lr = r & 15u;
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    double ref = 0.0;
                    for (uint32_t k = 0u; k < kK; ++k) {
                        ref += double(b2f(x_rm[m * kK + k])) * double(b2f(w_rm[r * kK + k]));
                    }
                    const uint32_t g0 = row1 ? 0u : (m >> 3);
                    const uint32_t mr = row1 ? 0u : (m & 7u);
                    const double dv = double(got[(strip * n_grp + g0) * 128u + mr * 16u + lr]);
                    const double e = std::fabs(dv - ref);
                    max_e = std::max(max_e, e);
                    num += e * e;
                    den += ref * ref;
                }
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            // Blackhole HiFi4 FPU internal adder across K=3072 has ~1.5-2.3e-4 rel_rms vs IEEE FP64.
            const bool ok = (max_e < 1e-2 && rel < 5e-4);
            all_ok = all_ok && ok;
            std::printf("  [GDP_DB row1=%u m=%2u] max=%.3e rel=%.3e %s\n", row1 ? 1u : 0u, m_rows, max_e, rel,
                        ok ? "PASS" : "FAIL");
        }

        // 2. GDP_CONV (opcode 21): 4-tap causal conv1d + exact SFPU SiLU + RNE BF16 (multi-window & variable win_nt)
        {
            std::vector<float> cw(4u * 64u);
            for (uint32_t i = 0u; i < 4u * 64u; ++i) {
                cw[i] = rf(1.2f);
            }
            const uint32_t n_win = 2u;
            const uint32_t win_toks = 16u, last_toks = 13u; // odd nt = 13!
            const uint32_t tot_t = win_toks + last_toks;
            std::vector<uint16_t> seq_x((3u + tot_t) * 64u, 0u);
            for (uint32_t t = 0u; t < 3u + tot_t; ++t) {
                for (uint32_t j = 0u; j < 64u; ++j) {
                    // Span wide range [-12, +12] to stress SiLU both positive & negative!
                    const float val = (t == 3u && j < 32u) ? (float(int(j) - 16) * 1.2f) : rf(3.0f);
                    seq_x[t * 64u + j] = f2b(val);
                }
            }
            const uint32_t l_cw = NC_PF_SCRATCH_ADDR + 0x0000u;
            const uint32_t l_in = NC_PF_SCRATCH_ADDR + 0x1000u;  // 2 x 0x2400
            const uint32_t l_out = NC_PF_SCRATCH_ADDR + 0x6000u; // 2 x 0x2000
            sess.write_l1(0u, root, l_cw, cw.data(), cw.size() * 4u);
            sess.write_l1(0u, root, l_in + 0x0000u, seq_x.data(), (3u + win_toks) * 128u);
            sess.write_l1(0u, root, l_in + 0x2400u, seq_x.data() + win_toks * 64u, (3u + last_toks) * 128u);

            NcGdpOpDesc d{};
            d.p0 = n_win;
            d.p1 = win_toks;
            d.p2 = last_toks;
            d.p3 = 0x2400u;
            d.p4 = 0x2000u;
            d.p5 = 0u;
            d.addr0 = l_cw;
            d.addr1 = l_in;
            d.addr2 = l_out;
            d.w_ready = n_win;
            d.o_free = n_win;
            exec_gdp(NC_PF_TRISC_GDP_CONV, d);

            std::vector<uint16_t> yc0(win_toks * 64u), yc1(last_toks * 64u);
            sess.read_l1(0u, root, l_out + 0x0000u, yc0.data(), yc0.size() * 2u);
            sess.read_l1(0u, root, l_out + 0x2000u, yc1.data(), yc1.size() * 2u);
            double max_e = 0.0, num = 0.0, den = 0.0;
            uint32_t max_ulp = 0u;
            for (uint32_t t = 0u; t < tot_t; ++t) {
                for (uint32_t j = 0u; j < 64u; ++j) {
                    double acc = 0.0;
                    for (uint32_t tap = 0u; tap < 4u; ++tap) {
                        acc += double(b2f(seq_x[(t + tap) * 64u + j])) * double(cw[tap * 64u + j]);
                    }
                    const double ref = ref_silu(acc);
                    const uint16_t ref_b = f2b(float(ref));
                    const uint16_t got_b = (t < win_toks) ? yc0[t * 64u + j] : yc1[(t - win_toks) * 64u + j];
                    const double e = std::fabs(double(b2f(got_b)) - double(b2f(ref_b)));
                    max_e = std::max(max_e, e);
                    num += e * e;
                    den += ref * ref;
                    if ((got_b & 0x8000u) == (ref_b & 0x8000u)) {
                        const uint32_t u = (got_b > ref_b) ? uint32_t(got_b - ref_b) : uint32_t(ref_b - got_b);
                        max_ulp = std::max(max_ulp, u);
                    }
                }
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            const bool ok = (rel < 1e-3 && max_ulp <= 1u);
            all_ok = all_ok && ok;
            std::printf("  [GDP_CONV 2win 16+13tok] max=%.3e rel=%.3e max_bf16_ulp=%u %s\n", max_e, rel, max_ulp,
                        ok ? "PASS" : "FAIL");

            // Also test flags=1 variable win_nt (multi-user decode batch: 2 users of 4 & 1 tokens)
            const uint32_t vn[2] = {4u, 1u};
            std::vector<uint16_t> ux0((3u + vn[0]) * 64u), ux1((3u + vn[1]) * 64u);
            for (auto &v : ux0) {
                v = f2b(rf(2.5f));
            }
            for (auto &v : ux1) {
                v = f2b(rf(2.5f));
            }
            sess.write_l1(0u, root, l_in + 0x0000u, ux0.data(), ux0.size() * 2u);
            sess.write_l1(0u, root, l_in + 0x2400u, ux1.data(), ux1.size() * 2u);
            NcGdpOpDesc dv{};
            dv.p0 = 2u;
            dv.p3 = 0x2400u;
            dv.p4 = 0x2000u;
            dv.p5 = 1u;
            dv.win_nt[0] = uint8_t(vn[0]);
            dv.win_nt[1] = uint8_t(vn[1]);
            dv.addr0 = l_cw;
            dv.addr1 = l_in;
            dv.addr2 = l_out;
            dv.w_ready = 2u;
            dv.o_free = 2u;
            exec_gdp(NC_PF_TRISC_GDP_CONV, dv);
            std::vector<uint16_t> vy0(vn[0] * 64u), vy1(vn[1] * 64u);
            sess.read_l1(0u, root, l_out + 0x0000u, vy0.data(), vy0.size() * 2u);
            sess.read_l1(0u, root, l_out + 0x2000u, vy1.data(), vy1.size() * 2u);
            uint32_t vmax_ulp = 0u;
            double vnum = 0.0, vden = 0.0;
            for (uint32_t u = 0u; u < 2u; ++u) {
                const auto &ux = (u == 0u) ? ux0 : ux1;
                const auto &vy = (u == 0u) ? vy0 : vy1;
                for (uint32_t t = 0u; t < vn[u]; ++t) {
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        double acc = 0.0;
                        for (uint32_t tap = 0u; tap < 4u; ++tap) {
                            acc += double(b2f(ux[(t + tap) * 64u + j])) * double(cw[tap * 64u + j]);
                        }
                        const double ref = ref_silu(acc);
                        const uint16_t ref_b = f2b(float(ref));
                        const uint16_t got_b = vy[t * 64u + j];
                        const double e = std::fabs(double(b2f(got_b)) - ref);
                        vnum += e * e;
                        vden += ref * ref;
                        const uint32_t ulp = (got_b > ref_b) ? uint32_t(got_b - ref_b) : uint32_t(ref_b - got_b);
                        vmax_ulp = std::max(vmax_ulp, ulp);
                    }
                }
            }
            const double vrel = std::sqrt(vnum / std::max(vden, 1e-30));
            const bool vok = (vrel < 3e-3 && vmax_ulp <= 1u);
            all_ok = all_ok && vok;
            std::printf("  [GDP_CONV flags=1 4+1tok] rel=%.3e max_bf16_ulp=%u %s\n", vrel, vmax_ulp,
                        vok ? "PASS" : "FAIL");
        }

        // 3. GDP_QKNORM (opcode 22): Per-head Q/K L2-norm + d = exp(-exp(A_log)*softplus(dec+dt_bias)) + beta
        {
            const uint32_t nt = 15u; // odd nt!
            const float a_log = 0.65f;
            const float dt_bias = -0.35f;
            const float neg_exp_a = -std::exp(a_log);
            std::vector<uint16_t> qk_in(4u * 2048u, 0u); // 4 vecs x (lo[16,64] + hi[16,64]) = 4 * 4096 B
            std::vector<float> db_in(128u, 0.0f);        // 2 blocks x 64 floats
            for (uint32_t v = 0u; v < 4u; ++v) {
                const float sc = (v == 0u) ? 2.5f : (v == 1u ? 0.05f : (v == 2u ? 8.0f : 1.0f));
                for (uint32_t t = 0u; t < nt; ++t) {
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        qk_in[v * 2048u + t * 64u + j] = f2b(rf(sc));
                        qk_in[v * 2048u + 1024u + t * 64u + j] = f2b(rf(sc));
                    }
                }
            }
            for (uint32_t t = 0u; t < nt; ++t) {
                db_in[t] = (float(int(t) - 7) * 3.0f); // [-21, +21] stress softplus & exp!
                db_in[64u + 0u * 16u + t] = float(int(t) - 7) * 2.5f;
                db_in[64u + 1u * 16u + t] = rf(6.0f);
                db_in[64u + 2u * 16u + t] = rf(12.0f);
            }
            const uint32_t l_qk = NC_PF_SCRATCH_ADDR + 0x00000u;
            const uint32_t l_db = NC_PF_SCRATCH_ADDR + 0x05000u;
            const uint32_t l_pkt = NC_PF_SCRATCH_ADDR + 0x06000u;
            sess.write_l1(0u, root, l_qk, qk_in.data(), qk_in.size() * 2u);
            sess.write_l1(0u, root, l_db, db_in.data(), db_in.size() * 4u);

            NcGdpOpDesc d{};
            d.p0 = nt;
            d.p1 = nc_math::f2u(neg_exp_a);
            d.p2 = nc_math::f2u(dt_bias);
            d.addr0 = l_qk;
            d.addr1 = l_db;
            d.addr2 = l_pkt;
            exec_gdp(NC_PF_TRISC_GDP_QKNORM, d);

            std::vector<float> pkt(0x8200u / 4u, 0.0f);
            sess.read_l1(0u, root, l_pkt, pkt.data(), pkt.size() * 4u);
            double max_qk = 0.0, num_qk = 0.0, den_qk = 0.0;
            for (uint32_t v = 0u; v < 4u; ++v) {
                for (uint32_t t = 0u; t < nt; ++t) {
                    double sq = 0.0;
                    double raw[128];
                    for (uint32_t j = 0u; j < 64u; ++j) {
                        raw[j] = double(b2f(qk_in[v * 2048u + t * 64u + j]));
                        raw[64u + j] = double(b2f(qk_in[v * 2048u + 1024u + t * 64u + j]));
                        sq += raw[j] * raw[j] + raw[64u + j] * raw[64u + j];
                    }
                    const double inv = (1.0 / std::sqrt(sq + 1e-6)) * ((v == 0u) ? (1.0 / std::sqrt(128.0)) : 1.0);
                    for (uint32_t j = 0u; j < 128u; ++j) {
                        const double ref = raw[j] * inv;
                        const double got = double(pkt[v * 2048u + t * 128u + j]);
                        const double e = std::fabs(got - ref);
                        max_qk = std::max(max_qk, e);
                        num_qk += e * e;
                        den_qk += ref * ref;
                    }
                }
            }
            double max_d = 0.0, max_b = 0.0;
            for (uint32_t t = 0u; t < nt; ++t) {
                const double rd = std::exp(-std::exp(double(a_log)) * ref_softplus(double(db_in[t]) + double(dt_bias)));
                max_d = std::max(max_d, std::fabs(double(pkt[0x8000u / 4u + t]) - rd));
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const double rb = ref_sigmoid(double(db_in[64u + hh * 16u + t]));
                    max_b = std::max(max_b, std::fabs(double(pkt[0x8100u / 4u + hh * 16u + t]) - rb));
                }
            }
            const double rel_qk = std::sqrt(num_qk / std::max(den_qk, 1e-30));
            const bool ok = (max_qk < 1e-4 && rel_qk < 1e-4 && max_d < 1e-4 && max_b < 1e-4);
            all_ok = all_ok && ok;
            std::printf("  [GDP_QKNORM nt=%u] qk(max=%.3e rel=%.3e) max|dd|=%.3e max|db|=%.3e %s\n", nt, max_qk, rel_qk,
                        max_d, max_b, ok ? "PASS" : "FAIL");
        }

        // 4. GDP_SSM (opcode 23): Resident-Dst pure-FP32 3-step Householder SSM (nv=4 & nv=16, 2 windows!)
        for (uint32_t sc = 0u; sc < 2u; ++sc) {
            const uint32_t nv = (sc == 0u) ? 4u : 16u;
            const uint32_t n_win = 2u;
            const uint32_t win_toks = (nv == 4u) ? 16u : 8u;
            const uint32_t last_toks = (nv == 4u) ? 11u : 5u;
            const uint32_t tot_t = win_toks + last_toks;
            const uint32_t dv0 = (nv == 4u) ? 12u : 32u; // non-zero dv0 offset!

            std::vector<float> s_init(nv * 128u);
            std::vector<double> s_ref(nv * 128u);
            for (uint32_t i = 0u; i < nv * 128u; ++i) {
                s_init[i] = rf(0.4f);
                s_ref[i] = double(s_init[i]);
            }
            const uint32_t in_stride = 0xA000u;
            const uint32_t out_stride = 0x1000u;
            std::vector<uint8_t> ring_in(2u * in_stride, 0u);
            std::vector<double> o_ref(tot_t * nv, 0.0);

            for (uint32_t wi = 0u; wi < n_win; ++wi) {
                const uint32_t wt = (wi == 0u) ? win_toks : last_toks;
                uint8_t *slot = ring_in.data() + wi * in_stride;
                auto *q_f = reinterpret_cast<float *>(slot + 0x0000u);
                auto *k0_f = reinterpret_cast<float *>(slot + 0x2000u);
                auto *k1_f = reinterpret_cast<float *>(slot + 0x4000u);
                auto *k2_f = reinterpret_cast<float *>(slot + 0x6000u);
                auto *d_f = reinterpret_cast<float *>(slot + 0x8000u);
                auto *b_f = reinterpret_cast<float *>(slot + 0x8100u);
                auto *v_b = reinterpret_cast<uint16_t *>(slot + 0x8200u);
                float *ks[3] = {k0_f, k1_f, k2_f};

                for (uint32_t t = 0u; t < wt; ++t) {
                    const uint32_t gt = wi * win_toks + t;
                    // Normalized Q (scaled by 128^-0.5) and K[0..2]
                    double qsq = 0.0;
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        q_f[t * 128u + i] = rf(1.0f);
                        qsq += double(q_f[t * 128u + i]) * double(q_f[t * 128u + i]);
                    }
                    const float qsc = float(1.0 / std::sqrt(qsq + 1e-6) / std::sqrt(128.0));
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        q_f[t * 128u + i] *= qsc;
                    }
                    for (uint32_t hh = 0u; hh < 3u; ++hh) {
                        double ksq = 0.0;
                        for (uint32_t i = 0u; i < 128u; ++i) {
                            ks[hh][t * 128u + i] = rf(1.0f);
                            ksq += double(ks[hh][t * 128u + i]) * double(ks[hh][t * 128u + i]);
                        }
                        const float ksc = float(1.0 / std::sqrt(ksq + 1e-6));
                        for (uint32_t i = 0u; i < 128u; ++i) {
                            ks[hh][t * 128u + i] *= ksc;
                        }
                        for (uint32_t j = 0u; j < 64u; ++j) {
                            v_b[hh * 1024u + t * 64u + j] = f2b(rf(1.5f));
                        }
                        b_f[hh * 16u + t] = float(ref_sigmoid(double(rf(3.0f))));
                    }
                    d_f[t] = float(std::exp(-std::fabs(double(rf(0.5f)))));

                    // Exact FP64 Householder reference matching tools/nc_reference.py!
                    for (uint32_t i = 0u; i < nv * 128u; ++i) {
                        s_ref[i] *= double(d_f[t]);
                    }
                    for (uint32_t hh = 0u; hh < 3u; ++hh) {
                        const double bm = double(b_f[hh * 16u + t]);
                        for (uint32_t r = 0u; r < nv; ++r) {
                            double vp = 0.0;
                            for (uint32_t i = 0u; i < 128u; ++i) {
                                vp += s_ref[r * 128u + i] * double(ks[hh][t * 128u + i]);
                            }
                            const double vt = double(b2f(v_b[hh * 1024u + t * 64u + dv0 + r]));
                            const double delta = bm * (vt - vp);
                            for (uint32_t i = 0u; i < 128u; ++i) {
                                s_ref[r * 128u + i] += delta * double(ks[hh][t * 128u + i]);
                            }
                        }
                    }
                    for (uint32_t r = 0u; r < nv; ++r) {
                        double dot = 0.0;
                        for (uint32_t i = 0u; i < 128u; ++i) {
                            dot += s_ref[r * 128u + i] * double(q_f[t * 128u + i]);
                        }
                        o_ref[gt * nv + r] = dot;
                    }
                }
            }

            const uint32_t l_st = NC_PF_SCRATCH_ADDR + 0x00000u;
            const uint32_t l_in = NC_PF_SCRATCH_ADDR + 0x04000u;
            const uint32_t l_out = NC_PF_SCRATCH_ADDR + 0x18000u;
            sess.write_l1(0u, root, l_st, s_init.data(), s_init.size() * 4u);
            sess.write_l1(0u, root, l_in, ring_in.data(), ring_in.size());

            NcGdpOpDesc d{};
            d.p0 = nv;
            d.p1 = n_win;
            d.p2 = win_toks;
            d.p3 = last_toks;
            d.p4 = in_stride;
            d.p5 = out_stride;
            d.p6 = dv0;
            d.addr0 = l_st;
            d.addr1 = l_in;
            d.addr2 = l_out;
            d.w_ready = n_win;
            d.o_free = n_win;
            exec_gdp(NC_PF_TRISC_GDP_SSM, d);

            std::vector<float> s_got(nv * 128u, 0.0f);
            std::vector<uint16_t> o_raw(2u * (out_stride / 2u), 0u);
            sess.read_l1(0u, root, l_st, s_got.data(), s_got.size() * 4u);
            sess.read_l1(0u, root, l_out, o_raw.data(), o_raw.size() * 2u);

            double max_ds = 0.0, num_s = 0.0, den_s = 0.0;
            for (uint32_t i = 0u; i < nv * 128u; ++i) {
                const double e = std::fabs(double(s_got[i]) - s_ref[i]);
                max_ds = std::max(max_ds, e);
                num_s += e * e;
                den_s += s_ref[i] * s_ref[i];
            }
            const double rel_s = std::sqrt(num_s / std::max(den_s, 1e-30));

            double max_do = 0.0, num_o = 0.0, den_o = 0.0;
            uint32_t max_o_ulp = 0u;
            const uint32_t o_u16_per_tok = (nv == 4u) ? 64u : 128u;
            for (uint32_t wi = 0u; wi < n_win; ++wi) {
                const uint32_t wt = (wi == 0u) ? win_toks : last_toks;
                const uint16_t *op = o_raw.data() + wi * (out_stride / 2u);
                for (uint32_t t = 0u; t < wt; ++t) {
                    const uint32_t gt = wi * win_toks + t;
                    const uint16_t *ot = op + t * o_u16_per_tok;
                    for (uint32_t g0 = 0u; g0 < (nv >> 2); ++g0) {
                        const uint16_t *rg = ot + (g0 >> 1) * 64u + (g0 & 1u);
                        const uint16_t got_v[4] = {rg[0u], rg[16u], rg[32u], rg[48u]};
                        for (uint32_t lr = 0u; lr < 4u; ++lr) {
                            const double ref = o_ref[gt * nv + g0 * 4u + lr];
                            const uint16_t ref_b = f2b(float(ref));
                            const uint16_t got_b = got_v[lr];
                            const double e = std::fabs(double(b2f(got_b)) - double(b2f(ref_b)));
                            max_do = std::max(max_do, e);
                            num_o += e * e;
                            den_o += ref * ref;
                            if ((got_b & 0x8000u) == (ref_b & 0x8000u)) {
                                const uint32_t u = (got_b > ref_b) ? uint32_t(got_b - ref_b) : uint32_t(ref_b - got_b);
                                max_o_ulp = std::max(max_o_ulp, u);
                            }
                        }
                    }
                }
            }
            const double rel_o = std::sqrt(num_o / std::max(den_o, 1e-30));
            const bool ok = (max_ds < 1e-4 && rel_s < 1e-4 && rel_o < 1e-3 && max_o_ulp <= 1u);
            all_ok = all_ok && ok;
            std::printf("  [GDP_SSM nv=%2u %utok] S(max=%.3e rel=%.3e) O(max=%.3e rel=%.3e ulp=%u) %s\n", nv, tot_t,
                        max_ds, rel_s, max_do, rel_o, max_o_ulp, ok ? "PASS" : "FAIL");
        }

        // 5. GDP_ONORM (opcode 24): Batched SFPU RMSNormGated(group_size=64, silu, eps=1e-5) -> RNE BF16
        {
            const uint32_t n_tok = 17u; // odd n_tok!
            std::vector<float> onw(64u);
            std::vector<uint16_t> o_in(n_tok * 64u), g_in(n_tok * 64u);
            for (uint32_t j = 0u; j < 64u; ++j) {
                onw[j] = rf(1.5f) + 0.5f;
            }
            for (uint32_t t = 0u; t < n_tok; ++t) {
                for (uint32_t j = 0u; j < 64u; ++j) {
                    o_in[t * 64u + j] = f2b(rf(2.0f));
                    g_in[t * 64u + j] = f2b((t == 0u && j < 32u) ? (float(int(j) - 16) * 1.2f) : rf(3.0f));
                }
            }
            const uint32_t l_w = NC_PF_SCRATCH_ADDR + 0x0000u;
            const uint32_t l_o = NC_PF_SCRATCH_ADDR + 0x0400u;
            const uint32_t l_g = NC_PF_SCRATCH_ADDR + 0x2000u;
            const uint32_t l_y = NC_PF_SCRATCH_ADDR + 0x4000u;
            sess.write_l1(0u, root, l_w, onw.data(), onw.size() * 4u);
            sess.write_l1(0u, root, l_o, o_in.data(), o_in.size() * 2u);
            sess.write_l1(0u, root, l_g, g_in.data(), g_in.size() * 2u);

            NcGdpOpDesc d{};
            d.p0 = n_tok;
            d.addr0 = l_w;
            d.addr1 = l_o;
            d.addr2 = l_g;
            d.addr3 = l_y;
            exec_gdp(NC_PF_TRISC_GDP_ONORM, d);

            std::vector<uint16_t> y_got(n_tok * 64u, 0u);
            sess.read_l1(0u, root, l_y, y_got.data(), y_got.size() * 2u);
            double max_e = 0.0, num = 0.0, den = 0.0;
            uint32_t max_ulp = 0u;
            for (uint32_t t = 0u; t < n_tok; ++t) {
                double z[64], sq = 0.0;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    z[j] = double(b2f(o_in[t * 64u + j])) * ref_silu(double(b2f(g_in[t * 64u + j])));
                    sq += z[j] * z[j];
                }
                const double ir = 1.0 / std::sqrt(sq / 64.0 + 1e-5);
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const double ref = z[j] * ir * double(onw[j]);
                    const uint16_t ref_b = f2b(float(ref));
                    const uint16_t got_b = y_got[t * 64u + j];
                    const double e = std::fabs(double(b2f(got_b)) - double(b2f(ref_b)));
                    max_e = std::max(max_e, e);
                    num += e * e;
                    den += ref * ref;
                    if ((got_b & 0x8000u) == (ref_b & 0x8000u)) {
                        const uint32_t u = (got_b > ref_b) ? uint32_t(got_b - ref_b) : uint32_t(ref_b - got_b);
                        max_ulp = std::max(max_ulp, u);
                    }
                }
            }
            const double rel = std::sqrt(num / std::max(den, 1e-30));
            const bool ok = (rel < 1e-3 && max_ulp <= 1u);
            all_ok = all_ok && ok;
            std::printf("  [GDP_ONORM n_tok=%u] max=%.3e rel=%.3e max_bf16_ulp=%u %s\n", n_tok, max_e, rel, max_ulp,
                        ok ? "PASS" : "FAIL");
        }
        // Unit test 6: WY-GDP Phase 1 (50u) + Phase 2 (51u) per-stage parity + exact silicon cycle profile!
        {
            constexpr uint32_t nt = 16u;
            constexpr uint32_t l_bundle = 0x050000u;
            constexpr uint32_t l_ws = 0x0B0000u;
            constexpr uint32_t l_qk = 0x090000u;
            constexpr uint32_t l_vtiles = 0x096000u;
            constexpr uint32_t l_in = 0x099000u;
            constexpr uint32_t l_st = 0x0A0000u;
            constexpr uint32_t l_st_bf16 = 0x0A1800u;
            constexpr uint32_t l_delta = 0x0A2000u;
            constexpr uint32_t l_oall = 0x0A3000u;

            // Synthetic realistic inputs (Q, K0..K2 [16,128] BF16; V0..V2 [16,64] BF16; g_tok, beta48; S_init[4,128])
            std::vector<uint16_t> qk_buf(4u * 2048u, 0u); // 4 vectors x (lo[16,64] + hi[16,64])
            double q_raw[16][128]{}, k_raw[48][128]{}, v_raw[48][64]{};
            for (uint32_t t = 0u; t < 16u; ++t) {
                for (uint32_t d = 0u; d < 128u; ++d) {
                    const uint16_t qv = f2b(float(std::sin(double(t * 31u + d * 7u + 1u)) * 0.7));
                    q_raw[t][d] = double(b2f(qv));
                    qk_buf[(d < 64u ? 0u : 1024u) + t * 64u + (d & 63u)] = qv;
                    for (uint32_t hh = 0u; hh < 3u; ++hh) {
                        const uint32_t s = t * 3u + hh;
                        const uint16_t kv = f2b(float(std::cos(double(s * 19u + d * 11u + 3u)) * 0.7));
                        k_raw[s][d] = double(b2f(kv));
                        qk_buf[(1u + (s >> 4)) * 2048u + (d < 64u ? 0u : 1024u) + (s & 15u) * 64u + (d & 63u)] = kv;
                    }
                }
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    for (uint32_t dv = 0u; dv < 64u; ++dv) {
                        const uint16_t vv = f2b(float(std::sin(double((t * 3u + hh) * 23u + dv * 5u + 2u)) * 0.5));
                        v_raw[t * 3u + hh][dv] = double(b2f(vv));
                    }
                }
            }
            // Tile V -> l_vtiles[4 cb_v][3 rb][16][16] BF16
            std::vector<uint16_t> vtiles(4u * 3u * 256u, 0u);
            for (uint32_t s = 0u; s < 48u; ++s) {
                for (uint32_t cb_v = 0u; cb_v < 4u; ++cb_v) {
                    for (uint32_t c0 = 0u; c0 < 16u; ++c0) {
                        vtiles[((cb_v * 3u + (s >> 4)) * 16u + (s & 15u)) * 16u + c0] =
                            f2b(float(v_raw[s][cb_v * 16u + c0]));
                    }
                }
            }
            double g_tok[16]{}, d_tok[16]{}, beta48[48]{};
            double g_acc = 0.0;
            for (uint32_t t = 0u; t < 16u; ++t) {
                const double g_t = -(0.25 + 0.35 * double(t & 3u));
                d_tok[t] = std::exp(g_t);
                g_acc += g_t;
                g_tok[t] = g_acc;
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    beta48[t * 3u + hh] = 0.45 + 0.12 * double((t + hh) % 5u);
                }
            }
            std::vector<uint8_t> in_buf(nc_pf_mixer::kW2InTotalBytes, 0u);
            auto *dg = reinterpret_cast<float *>(in_buf.data() + nc_pf_mixer::kW2InDGOff);
            for (uint32_t ti = 0u; ti < 16u; ++ti) {
                for (uint32_t tj = 0u; tj <= ti; ++tj) {
                    dg[ti * 16u + tj] = float(g_tok[ti] - g_tok[tj]);
                }
            }
            auto *gaux = reinterpret_cast<float *>(in_buf.data() + nc_pf_mixer::kW2InGAuxOff);
            for (uint32_t t = 0u; t < 16u; ++t) {
                gaux[0u * 16u + t] = float(g_tok[t]);
                gaux[1u * 16u + t] = float(g_tok[15] - g_tok[t]);
                gaux[2u * 16u + t] = float(g_tok[15]);
            }
            auto *btile = reinterpret_cast<float *>(in_buf.data() + nc_pf_mixer::kW2InBetaTileOff);
            auto *brow = reinterpret_cast<float *>(in_buf.data() + nc_pf_mixer::kW2InBetaRowOff);
            for (uint32_t rb = 0u; rb < 3u; ++rb) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        btile[(rb * 4u + r) * 16u + col] = float(beta48[rb * 16u + col]);
                    }
                }
                for (uint32_t r = 0u; r < 16u; ++r) {
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        brow[(rb * 16u + r) * 16u + col] = float(beta48[rb * 16u + r]);
                    }
                }
            }
            std::vector<uint16_t> schur_masks(5u * 256u, 0u);
            nc_pf_mixer::fill_wy_schur_masks(schur_masks.data());
            // Exact FP64 CPU reference for BOTH WY intermediates AND sequential 3-step Householder SSM!
            double Q[16][128]{}, K[48][128]{}, Ksc[48][128]{}, Kend[48][128]{}, Qsc[16][128]{};
            for (uint32_t t = 0u; t < 16u; ++t) {
                double sq = 1e-6;
                for (uint32_t d = 0u; d < 128u; ++d) sq += q_raw[t][d] * q_raw[t][d];
                const double ir = (1.0 / std::sqrt(sq)) * (1.0 / std::sqrt(128.0));
                for (uint32_t d = 0u; d < 128u; ++d) {
                    Q[t][d] = q_raw[t][d] * ir;
                    Qsc[t][d] = Q[t][d] * std::exp(g_tok[t]);
                }
            }
            for (uint32_t s = 0u; s < 48u; ++s) {
                double sq = 1e-6;
                for (uint32_t d = 0u; d < 128u; ++d) sq += k_raw[s][d] * k_raw[s][d];
                const double ir = 1.0 / std::sqrt(sq);
                const uint32_t t = s / 3u;
                for (uint32_t d = 0u; d < 128u; ++d) {
                    K[s][d] = k_raw[s][d] * ir;
                    Ksc[s][d] = K[s][d] * beta48[s] * std::exp(g_tok[t]);
                    Kend[s][d] = K[s][d] * std::exp(g_tok[15] - g_tok[t]);
                }
            }
            double A[48][48]{}, M_ref[16][48]{}, T_ref[48][48]{};
            for (uint32_t i = 0u; i < 48u; ++i) {
                for (uint32_t j = 0u; j < i; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < 128u; ++d) dot += K[i][d] * K[j][d];
                    A[i][j] = dot * std::exp(g_tok[i / 3u] - g_tok[j / 3u]) * beta48[i];
                }
            }
            for (uint32_t t = 0u; t < 16u; ++t) {
                for (uint32_t j = 0u; j <= 3u * t + 2u; ++j) {
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < 128u; ++d) dot += Q[t][d] * K[j][d];
                    M_ref[t][j] = dot * std::exp(g_tok[t] - g_tok[j / 3u]);
                }
            }
            for (uint32_t i = 0u; i < 48u; ++i) {
                T_ref[i][i] = 1.0;
                for (uint32_t j = 0u; j < i; ++j) {
                    double acc = 0.0;
                    for (uint32_t p = j; p < i; ++p) acc += A[i][p] * T_ref[p][j];
                    T_ref[i][j] = -acc;
                }
            }
            double W_ref[48][128]{}, U_ref[48][64]{};
            for (uint32_t i = 0u; i < 48u; ++i) {
                for (uint32_t p = 0u; p <= i; ++p) {
                    for (uint32_t d = 0u; d < 128u; ++d) W_ref[i][d] += T_ref[i][p] * Ksc[p][d];
                    for (uint32_t dv = 0u; dv < 64u; ++dv) U_ref[i][dv] += T_ref[i][p] * (beta48[p] * v_raw[p][dv]);
                }
            }
            // Sequential reference for sl4 = 0 (dv = 0..3)
            double S_ref[4][128]{}, O_ref[4][16]{};
            std::vector<float> st_init(8u * 8u * 16u, 0.0f);
            for (uint32_t r = 0u; r < 4u; ++r) {
                for (uint32_t d = 0u; d < 128u; ++d) {
                    const float sv = std::cos(float(r * 41u + d * 13u + 5u)) * 0.35f;
                    S_ref[r][d] = double(sv);
                    st_init[((d >> 4) * 8u + r) * 16u + (d & 15u)] = sv;
                }
            }
            for (uint32_t t = 0u; t < 16u; ++t) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t d = 0u; d < 128u; ++d) S_ref[r][d] *= d_tok[t];
                }
                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                    const uint32_t s = t * 3u + hh;
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        double vp = 0.0;
                        for (uint32_t d = 0u; d < 128u; ++d) vp += S_ref[r][d] * K[s][d];
                        const double del = beta48[s] * (v_raw[s][r] - vp);
                        for (uint32_t d = 0u; d < 128u; ++d) S_ref[r][d] += del * K[s][d];
                    }
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    double o = 0.0;
                    for (uint32_t d = 0u; d < 128u; ++d) o += S_ref[r][d] * Q[t][d];
                    O_ref[r][t] = o;
                }
            }

            // Upload inputs and run WY_P1 (50u) on core 0
            sess.write_l1(0u, root, l_qk, qk_buf.data(), qk_buf.size() * 2u);
            sess.write_l1(0u, root, l_vtiles, vtiles.data(), vtiles.size() * 2u);
            sess.write_l1(0u, root, l_in, in_buf.data(), in_buf.size());
            sess.write_l1(0u, root, l_ws + nc_pf_mixer::kW2WsI16Off, schur_masks.data(), schur_masks.size() * 2u);
            sess.write_l1(0u, root, l_st, st_init.data(), st_init.size() * 4u);

            auto exec_mixer = [&](uint32_t opcode, const NcPfMixerDesc &desc) {
                sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, &desc, sizeof(desc));
                NcDecCmd cmd{};
                cmd.go = ++cmd_seq;
                cmd.op = NC_OP_UNIT_TRISC;
                cmd.m_rows = opcode;
                sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                              sizeof(cmd) - 4u);
                sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
                wait_done(cmd_seq);
            };
            NcPfMixerDesc md{};
            md.p0 = nt;
            md.addr0 = l_qk;
            md.addr1 = l_vtiles;
            md.addr2 = l_in;
            md.addr3 = l_bundle;
            md.addr4 = l_ws;
            exec_mixer(NC_PF_TRISC_GDP_WY_P1, md);
            NcPfMixerDesc md_out{};
            sess.read_l1(0u, root, NC_PF_MIXER_OP_ADDR, &md_out, sizeof(md_out));
            const uint32_t cyc_p1 = md_out.reserved[0];

            // Read back workspace & bundle intermediates and check EVERY stage!
            std::vector<uint8_t> ws_got(nc_pf_mixer::kW2WsTotalBytes);
            std::vector<uint8_t> bnd_got(nc_pf_mixer::kW2WyBundleBytes);
            sess.read_l1(0u, root, l_ws, ws_got.data(), ws_got.size());
            sess.read_l1(0u, root, l_bundle, bnd_got.data(), bnd_got.size());

            auto rel_bf16_tiled = [&](const uint16_t *got, uint32_t rb_n, uint32_t cb_n, auto ref_fn) -> double {
                double num = 0.0, den = 0.0;
                for (uint32_t rb = 0u; rb < rb_n; ++rb)
                    for (uint32_t cb = 0u; cb < cb_n; ++cb)
                        for (uint32_t r = 0u; r < 16u; ++r)
                            for (uint32_t col = 0u; col < 16u; ++col) {
                                const double gv = double(b2f(got[((rb * cb_n + cb) * 16u + r) * 16u + col]));
                                const double rv = ref_fn(rb * 16u + r, cb * 16u + col);
                                num += (gv - rv) * (gv - rv);
                                den += rv * rv;
                            }
                return std::sqrt(num / std::max(den, 1e-30));
            };
            // --- S5B_V2_PREFILL ---
            auto rel_f32_tiled = [&](const float *got, uint32_t rb_n, uint32_t cb_n, auto ref_fn) -> double {
                double num = 0.0, den = 0.0;
                for (uint32_t rb = 0u; rb < rb_n; ++rb)
                    for (uint32_t cb = 0u; cb < cb_n; ++cb)
                        for (uint32_t r = 0u; r < 16u; ++r)
                            for (uint32_t col = 0u; col < 16u; ++col) {
                                const double gv = double(got[((rb * cb_n + cb) * 16u + r) * 16u + col]);
                                const double rv = ref_fn(rb * 16u + r, cb * 16u + col);
                                num += (gv - rv) * (gv - rv);
                                den += rv * rv;
                            }
                return std::sqrt(num / std::max(den, 1e-30));
            };
            const double rel_K = rel_f32_tiled(reinterpret_cast<const float *>(ws_got.data() + nc_pf_mixer::kW2WsKOff),
                                               3u, 8u, [&](uint32_t r, uint32_t c) { return K[r][c]; });
            const double rel_Q = rel_f32_tiled(reinterpret_cast<const float *>(ws_got.data() + nc_pf_mixer::kW2WsQOff),
                                               1u, 8u, [&](uint32_t r, uint32_t c) { return Q[r][c]; });
            const double rel_Ksc = rel_f32_tiled(reinterpret_cast<const float *>(ws_got.data() + nc_pf_mixer::kW2WsKscOff),
                                                 3u, 8u, [&](uint32_t r, uint32_t c) { return Ksc[r][c]; });
            const double rel_Kend = rel_f32_tiled(reinterpret_cast<const float *>(bnd_got.data() + nc_pf_mixer::kW2WyKendOff),
                                                  3u, 8u, [&](uint32_t r, uint32_t c) { return Kend[r][c]; });
            const double rel_Qsc = rel_f32_tiled(reinterpret_cast<const float *>(bnd_got.data() + nc_pf_mixer::kW2WyQscOff),
                                                 1u, 8u, [&](uint32_t r, uint32_t c) { return Qsc[r][c]; });
            const double rel_M = rel_f32_tiled(reinterpret_cast<const float *>(bnd_got.data() + nc_pf_mixer::kW2WyMOff),
                                               1u, 3u, [&](uint32_t r, uint32_t c) { return M_ref[r][c]; });
            const double rel_W = rel_f32_tiled(reinterpret_cast<const float *>(bnd_got.data() + nc_pf_mixer::kW2WyWOff),
                                               3u, 8u, [&](uint32_t r, uint32_t c) { return W_ref[r][c]; });
            (void)rel_bf16_tiled;
            // --- /S5B_V2_PREFILL ---
            // Check A_diag (reconstructed from Schur FP32 [D2,B2,B4,B8]) + T (6 FP32 tiles) + U^T (sl4=0)
            double a_num = 0.0, a_den = 0.0, t_num = 0.0, t_den = 0.0, u_num = 0.0, u_den = 0.0;
            const auto *ad_got = reinterpret_cast<const float *>(ws_got.data() + nc_pf_mixer::kW2WsADiagOff);
            const auto *t_got = reinterpret_cast<const float *>(ws_got.data() + nc_pf_mixer::kW2WsTOff);
            for (uint32_t d0 = 0u; d0 < 3u; ++d0) {
                const float *sb = ad_got + d0 * 1024u;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const uint32_t idx = r * 16u + c;
                        const double d2v = double(sb[0u + idx]) - ((r == c) ? 1.0 : 0.0);
                        const double ga = -d2v + double(sb[256u + idx]) + double(sb[512u + idx]) +
                                          double(sb[768u + idx]);
                        const double ra = A[d0 * 16u + r][d0 * 16u + c];
                        a_num += (ga - ra) * (ga - ra);
                        a_den += ra * ra;
                    }
                }
            }
            for (uint32_t rb = 0u; rb < 3u; ++rb) {
                for (uint32_t cb = 0u; cb <= rb; ++cb) {
                    const uint32_t tidx = nc_pf_mixer::kW2TIdx[rb][cb];
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            const double gt = double(t_got[tidx * 256u + r * 16u + c]);
                            const double rt = T_ref[rb * 16u + r][cb * 16u + c];
                            t_num += (gt - rt) * (gt - rt);
                            t_den += rt * rt;
                        }
                    }
                }
            }
            // --- S5B_V2_PREFILL ---
            const auto *ut_got = reinterpret_cast<const float *>(bnd_got.data() + nc_pf_mixer::kW2WyUTOff);
            for (uint32_t sl4 = 0u; sl4 < 16u; ++sl4) {
                for (uint32_t nb = 0u; nb < 3u; ++nb) {
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            const double gu = double(ut_got[sl4 * 192u + (nb * 4u + r) * 16u + c]);
                            const double ru = U_ref[nb * 16u + c][sl4 * 4u + r];
                            u_num += (gu - ru) * (gu - ru);
                            u_den += ru * ru;
                        }
                    }
                }
            }
            // --- /S5B_V2_PREFILL ---
            const double rel_Ad = std::sqrt(a_num / std::max(a_den, 1e-30));
            const double rel_T = std::sqrt(t_num / std::max(t_den, 1e-30));
            const double rel_U = std::sqrt(u_num / std::max(u_den, 1e-30));

            (void)S_ref;
            (void)O_ref;
            // Run WY_P2 (51u) for 4 sequential windows (sl4=13, 4 copies of bundle in ring!)
            const uint32_t test_sl4 = 13u;
            double S_ref4[4][128]{}, O_ref4[4][4][16]{};
            for (uint32_t r = 0u; r < 4u; ++r)
                for (uint32_t d = 0u; d < 128u; ++d) S_ref4[r][d] = double(st_init[((d >> 4) * 8u + r) * 16u + (d & 15u)]);
            for (uint32_t w = 0u; w < 4u; ++w) {
                for (uint32_t t = 0u; t < 16u; ++t) {
                    for (uint32_t r = 0u; r < 4u; ++r)
                        for (uint32_t d = 0u; d < 128u; ++d) S_ref4[r][d] *= d_tok[t];
                    for (uint32_t hh = 0u; hh < 3u; ++hh) {
                        const uint32_t s = t * 3u + hh;
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            double vp = 0.0;
                            for (uint32_t d = 0u; d < 128u; ++d) vp += S_ref4[r][d] * K[s][d];
                            const double del = beta48[s] * (v_raw[s][test_sl4 * 4u + r] - vp);
                            for (uint32_t d = 0u; d < 128u; ++d) S_ref4[r][d] += del * K[s][d];
                        }
                    }
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        double ov = 0.0;
                        for (uint32_t d = 0u; d < 128u; ++d) ov += S_ref4[r][d] * Q[t][d];
                        O_ref4[w][r][t] = ov;
                    }
                }
            }
            // --- S5B_V2_PREFILL ---
            constexpr uint32_t l_ring = 0x0D0000u;
            constexpr uint32_t kTestRingStride = 0x0F000u; // 60,672 B shared + 768 B U^T[test_sl4]
            for (uint32_t w = 0u; w < 4u; ++w) {
                sess.write_l1(0u, root, l_ring + w * kTestRingStride, bnd_got.data(), nc_pf_mixer::kW2WySharedBytes);
                sess.write_l1(0u, root, l_ring + w * kTestRingStride + nc_pf_mixer::kW2WyUTOff,
                              bnd_got.data() + nc_pf_mixer::kW2WyUTOff + test_sl4 * 768u, 768u);
            }
            NcPfMixerDesc md2{};
            md2.mode = 1u;
            md2.p0 = 4u;
            md2.p1 = test_sl4;
            md2.p2 = kTestRingStride;
            // --- /S5B_V2_PREFILL ---
            md2.p3 = 3u;
            md2.addr0 = l_st;
            md2.addr1 = l_ring;
            md2.addr2 = l_oall;
            md2.addr3 = l_st_bf16;
            md2.addr4 = l_delta;
            md2.w_ready = 4u;
            exec_mixer(NC_PF_TRISC_GDP_WY_P2, md2);
            sess.read_l1(0u, root, NC_PF_MIXER_OP_ADDR, &md_out, sizeof(md_out));
            const uint32_t cyc_p2 = md_out.reserved[0];

            std::vector<uint16_t> o_got(4u * 64u, 0u);
            std::vector<float> s_got(8u * 8u * 16u, 0.0f);
            sess.read_l1(0u, root, l_oall, o_got.data(), o_got.size() * 2u);
            sess.read_l1(0u, root, l_st, s_got.data(), s_got.size() * 4u);
            double o_num = 0.0, o_den = 0.0, s_num = 0.0, s_den = 0.0;
            for (uint32_t w = 0u; w < 4u; ++w) {
                for (uint32_t r = 0u; r < 4u; ++r) {
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        const double go = double(b2f(o_got[w * 64u + r * 16u + t]));
                        o_num += (go - O_ref4[w][r][t]) * (go - O_ref4[w][r][t]);
                        o_den += O_ref4[w][r][t] * O_ref4[w][r][t];
                    }
                }
            }
            for (uint32_t r = 0u; r < 4u; ++r) {
                for (uint32_t d = 0u; d < 128u; ++d) {
                    const double gs = double(s_got[((d >> 4) * 8u + r) * 16u + (d & 15u)]);
                    s_num += (gs - S_ref4[r][d]) * (gs - S_ref4[r][d]);
                    s_den += S_ref4[r][d] * S_ref4[r][d];
                }
            }
            const double rel_O = std::sqrt(o_num / std::max(o_den, 1e-30));
            const double rel_S = std::sqrt(s_num / std::max(s_den, 1e-30));
            const bool wy_ok = (rel_O < 0.03 && rel_S < 0.02);
            all_ok = all_ok && wy_ok;
            std::printf("  [GDP_WY_P1+P2 4win sl4=%u] cyc(P1=%u P2_4w=%u) rel: K=%.4f Q=%.4f Ksc=%.4f Kend=%.4f Qsc=%.4f Ad=%.4f M=%.4f T=%.4f W=%.4f U16=%.4f -> O4=%.4f S4=%.4f %s\n",
                        test_sl4, cyc_p1, cyc_p2, rel_K, rel_Q, rel_Ksc, rel_Kend, rel_Qsc, rel_Ad, rel_M, rel_T, rel_W, rel_U,
                        rel_O, rel_S, wy_ok ? "PASS" : "FAIL");
        }
        // --- S5B_V2_PREFILL ---
        {
            // Verify NC_PF_TRISC_DSA_BFP8_PACK (HW PACR 0x061u) vs nc_dsa_util::pack_bfp8_16tok_kv_idx_int (SW RNE)!
            std::vector<uint16_t> k_tail(16u * 256u), v_tail(16u * 256u), ki_tail(16u * 128u);
            uint32_t s = 0x13579BDFu;
            auto rndf = [&]() -> float {
                s = s * 1664525u + 1013904223u;
                return (float(int32_t(s)) / 2147483648.0f) * 3.5f;
            };
            for (auto &x : k_tail) { x = f2b(rndf()); }
            for (auto &x : v_tail) { x = f2b(rndf()); }
            for (auto &x : ki_tail) { x = f2b(rndf()); }
            std::vector<uint8_t> sw_blk(NC_DSA_BLK_BYTES, 0u), hw_blk(NC_DSA_BLK_BYTES, 0u);
            nc_dsa_util::pack_bfp8_16tok_kv_idx_int(k_tail.data(), v_tail.data(), ki_tail.data(), sw_blk.data());
            std::vector<uint16_t> faces(10240u, 0u);
            for (uint32_t t = 0u; t < 16u; ++t) {
                for (uint32_t f = 0u; f < 16u; ++f) {
                    std::memcpy(faces.data() + (f * 16u + t) * 16u, k_tail.data() + t * 256u + f * 16u, 32u);
                    std::memcpy(faces.data() + 4096u + (f * 16u + t) * 16u, v_tail.data() + t * 256u + f * 16u, 32u);
                }
                for (uint32_t f = 0u; f < 8u; ++f) {
                    std::memcpy(faces.data() + 8192u + (f * 16u + t) * 16u, ki_tail.data() + t * 128u + f * 16u, 32u);
                }
            }
            const uint32_t l_faces = NC_PF_SCRATCH_ADDR + 0x0000u;
            const uint32_t l_out = NC_PF_SCRATCH_ADDR + 0x6000u;
            sess.write_l1(0u, root, l_faces, faces.data(), faces.size() * 2u);
            NcPfMixerDesc md{};
            md.addr0 = l_faces;
            md.addr1 = l_out;
            sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, &md, sizeof(md));
            NcDecCmd cmd{};
            cmd.go = ++cmd_seq;
            cmd.op = NC_OP_UNIT_TRISC;
            cmd.m_rows = NC_PF_TRISC_DSA_BFP8_PACK;
            sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                          sizeof(cmd) - 4u);
            sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
            wait_done(cmd_seq);
            sess.read_l1(0u, root, l_out, hw_blk.data(), hw_blk.size());
            uint32_t exp_diff = 0u, dat_diff = 0u, dat_diff_gt1 = 0u;
            double num = 0.0, den = 0.0;
            auto check_sec = [&](uint32_t off, uint32_t nf) {
                for (uint32_t r = 0u; r < nf * 16u; ++r) {
                    const uint8_t se = sw_blk[off + r], he = hw_blk[off + r];
                    if (se != he) { ++exp_diff; }
                    float sf[16], hf[16];
                    nc_math::unpack_bfp8_section_dev(se, sw_blk.data() + off + nf * 16u + r * 16u, sf);
                    nc_math::unpack_bfp8_section_dev(he, hw_blk.data() + off + nf * 16u + r * 16u, hf);
                    for (uint32_t i = 0u; i < 16u; ++i) {
                        const uint8_t sd = sw_blk[off + nf * 16u + r * 16u + i];
                        const uint8_t hd = hw_blk[off + nf * 16u + r * 16u + i];
                        if (sd != hd) {
                            ++dat_diff;
                            if (std::abs(int(sd & 0x7Fu) - int(hd & 0x7Fu)) > 1 || ((sd ^ hd) & 0x80u)) {
                                ++dat_diff_gt1;
                            }
                        }
                        num += double(sf[i] - hf[i]) * double(sf[i] - hf[i]);
                        den += double(sf[i]) * double(sf[i]);
                    }
                }
            };
            check_sec(0u, 16u);
            check_sec(4352u, 16u);
            check_sec(8704u, 8u);
            std::printf("  [DSA_BFP8_PACK vs SW_INT] exp_diff=%u dat_diff=%u/10240 gt1=%u rel=%.6e %s\n",
                        exp_diff, dat_diff, dat_diff_gt1, std::sqrt(num / std::max(den, 1e-30)),
                        (exp_diff == 0u && dat_diff == 0u) ? "BIT-EXACT" : "DIFFERS");
        }
        // --- /S5B_V2_PREFILL ---
        std::printf("[unit-gdp] OVERALL: %s\n", all_ok ? "ALL 5 SUB-KERNELS PASS" : "FAIL");
        unit_all_ok = unit_all_ok && all_ok;
        }
        if (run_unit_vec) {
        std::printf("[unit-vec] 1-chip overlay_prefill booted (%zu cores, backend=%s)!\n", g.coords.size(),
                    use_sim ? "ttsim" : "silicon");

        bool unit_ok = true;
        auto exec_unit_op = [&](uint32_t opcode) {
            NcDecCmd cmd{};
            cmd.go = ++cmd_seq;
            cmd.op = NC_OP_UNIT_TRISC;
            cmd.m_rows = opcode;
            sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u,
                          sizeof(cmd) - 4u);
            sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
            wait_done(cmd_seq);
        };
        auto exec_vec = [&](uint32_t opcode, const NcVecOpDesc &desc) {
            sess.write_l1(0u, root, NC_VEC_OP_ADDR, reinterpret_cast<const uint8_t *>(&desc), sizeof(desc));
            exec_unit_op(opcode);
        };
        auto bf16_ulp_diff = [](uint16_t a, uint16_t b) -> uint32_t {
            if (a == b) {
                return 0u;
            }
            if ((a & 0x7FFFu) == 0u && (b & 0x7FFFu) == 0u) {
                return 0u;
            }
            auto ord = [](uint16_t u) -> int32_t { return (u & 0x8000u) ? -int32_t(u & 0x7FFFu) : int32_t(u); };
            const int32_t d = ord(a) - ord(b);
            return uint32_t(d < 0 ? -d : d);
        };

        // 1. SFPU_RELU2_BLK: mode=2 (FP32 -> BF16 across [-30, +30] + edge values) & mode=0 (BF16 64x64)
        {
            constexpr uint32_t N = 4096u;
            std::vector<float> inp(N);
            for (uint32_t i = 0u; i < N; ++i) {
                inp[i] = -30.0f + 60.0f * (float(i) / float(N - 1u));
            }
            const float edges[] = {-100.0f, -16.0f, -1.0f, -1e-6f, -0.0f, 0.0f, 1e-6f, 0.25f, 1.0f, 16.0f, 30.0f,
                                   100.0f};
            for (size_t k = 0; k < sizeof(edges) / sizeof(edges[0]); ++k) {
                inp[k] = edges[k];
            }
            sess.write_l1(0u, root, NC_PF_SCRATCH_ADDR, reinterpret_cast<const uint8_t *>(inp.data()), N * 4u);
            NcVecOpDesc vd{};
            vd.mode = 2u;
            vd.n_rows = 256u;
            vd.src0_l1 = NC_PF_SCRATCH_ADDR;
            vd.out0_l1 = NC_PF_SCRATCH_ADDR + 0x10000u;
            exec_vec(NC_PF_TRISC_SFPU_RELU2_BLK, vd);
            std::vector<uint16_t> got(N);
            sess.read_l1(0u, root, vd.out0_l1, reinterpret_cast<uint8_t *>(got.data()), N * 2u);
            float max_abs = 0.0f;
            uint32_t max_ulp = 0u;
            for (uint32_t i = 0u; i < N; ++i) {
                const float ref_f = nc_math::clamped_relu2(inp[i]);
                const uint16_t ref_b = nc_math::f32_to_bf16(ref_f);
                max_abs = std::max(max_abs, std::fabs(nc_math::bf16_to_f32(got[i]) - nc_math::bf16_to_f32(ref_b)));
                max_ulp = std::max(max_ulp, bf16_ulp_diff(got[i], ref_b));
            }
            const bool ok1 = (max_ulp <= 1u);
            unit_ok &= ok1;
            std::printf("  [RELU2_BLK mode=2 FP32->BF16 4096] max_abs=%.4e max_ulp=%u %s\n", max_abs, max_ulp,
                        ok1 ? "PASS" : "FAIL");

            // mode=0 BF16 in-place 64x64
            std::vector<uint16_t> inp_b(N);
            for (uint32_t i = 0u; i < N; ++i) {
                inp_b[i] = nc_math::f32_to_bf16(inp[i]);
            }
            sess.write_l1(0u, root, NC_PF_SCRATCH_ADDR, reinterpret_cast<const uint8_t *>(inp_b.data()), N * 2u);
            vd = NcVecOpDesc{};
            vd.mode = 0u;
            vd.n_rows = 256u;
            vd.src0_l1 = NC_PF_SCRATCH_ADDR;
            vd.out0_l1 = NC_PF_SCRATCH_ADDR;
            exec_vec(NC_PF_TRISC_SFPU_RELU2_BLK, vd);
            sess.read_l1(0u, root, NC_PF_SCRATCH_ADDR, reinterpret_cast<uint8_t *>(got.data()), N * 2u);
            max_abs = 0.0f;
            max_ulp = 0u;
            for (uint32_t i = 0u; i < N; ++i) {
                const uint16_t ref_b = nc_math::f32_to_bf16(nc_math::clamped_relu2(nc_math::bf16_to_f32(inp_b[i])));
                max_abs = std::max(max_abs, std::fabs(nc_math::bf16_to_f32(got[i]) - nc_math::bf16_to_f32(ref_b)));
                max_ulp = std::max(max_ulp, bf16_ulp_diff(got[i], ref_b));
            }
            const bool ok2 = (max_ulp <= 1u);
            unit_ok &= ok2;
            std::printf("  [RELU2_BLK mode=0 BF16->BF16 64x64] max_abs=%.4e max_ulp=%u %s\n", max_abs, max_ulp,
                        ok2 ? "PASS" : "FAIL");
        }

        // 2. SFPU_WIDE_READ mode=0 (Prefill 3072) & mode=1+2 (Decode 2-pass odd/even m_rows)
        {
            constexpr uint32_t D = NC_DIM;
            const float alpha[3] = {0.75f, 0.5f, 0.25f};
            std::vector<uint16_t> r0(D), r1(D), r2(D);
            std::vector<float> nw(D);
            for (uint32_t i = 0u; i < D; ++i) {
                r0[i] = nc_math::f32_to_bf16(std::sin(float(i * 13u + 1u)) * 1.7f);
                r1[i] = nc_math::f32_to_bf16(std::cos(float(i * 7u + 3u)) * 1.1f);
                r2[i] = nc_math::f32_to_bf16(std::sin(float(i * 29u + 5u)) * 0.8f);
                nw[i] = 0.7f + 0.6f * std::cos(float(i * 11u + 2u));
            }
            const uint32_t a_r0 = NC_PF_SCRATCH_ADDR + 0x0000u;
            const uint32_t a_r1 = NC_PF_SCRATCH_ADDR + 0x2000u;
            const uint32_t a_r2 = NC_PF_SCRATCH_ADDR + 0x4000u;
            const uint32_t a_nw = NC_PF_SCRATCH_ADDR + 0x6000u;
            const uint32_t a_out = NC_PF_SCRATCH_ADDR + 0xA000u;
            const uint32_t a_aux = NC_PF_SCRATCH_ADDR + 0xC000u;
            sess.write_l1(0u, root, a_r0, reinterpret_cast<const uint8_t *>(r0.data()), D * 2u);
            sess.write_l1(0u, root, a_r1, reinterpret_cast<const uint8_t *>(r1.data()), D * 2u);
            sess.write_l1(0u, root, a_r2, reinterpret_cast<const uint8_t *>(r2.data()), D * 2u);
            sess.write_l1(0u, root, a_nw, reinterpret_cast<const uint8_t *>(nw.data()), D * 4u);

            NcVecOpDesc vd{};
            vd.mode = 0u;
            vd.n_rows = D >> 4;
            vd.src0_l1 = a_r0;
            vd.src1_l1 = a_r1;
            vd.src2_l1 = a_r2;
            vd.src3_l1 = a_nw;
            vd.out0_l1 = a_out;
            vd.aux_l1 = a_aux;
            vd.p0_bits = nc_math::f2u(alpha[0]);
            vd.p1_bits = nc_math::f2u(alpha[1]);
            vd.p2_bits = nc_math::f2u(alpha[2]);
            vd.p3_bits = nc_math::f2u(1.0f / float(D));
            vd.p4_bits = nc_math::f2u(1e-5f);
            exec_vec(NC_PF_TRISC_SFPU_WIDE_READ, vd);

            // Blackhole SFP_STOCH_RND(rnd_mode=0, mod1=1) rounds half-away-from-zero: (u + 0x8000) >> 16.
            auto sfpu_bf16_rnd = [](float x) -> uint16_t {
                return uint16_t((nc_math::f2u(x) + 0x8000u) >> 16);
            };
            std::vector<uint16_t> got(D);
            sess.read_l1(0u, root, a_out, reinterpret_cast<uint8_t *>(got.data()), D * 2u);
            double sq = 0.0;
            std::vector<float> mv(D);
            for (uint32_t i = 0u; i < D; ++i) {
                const float vr = alpha[0] * nc_math::bf16_to_f32(r0[i]) + alpha[1] * nc_math::bf16_to_f32(r1[i]) +
                                 alpha[2] * nc_math::bf16_to_f32(r2[i]);
                mv[i] = nc_math::bf16_to_f32(sfpu_bf16_rnd(vr));
                sq += double(mv[i]) * double(mv[i]);
            }
            const float ir = 1.0f / std::sqrt(float(sq) / float(D) + 1e-5f);
            float max_abs = 0.0f;
            uint32_t max_ulp = 0u;
            for (uint32_t i = 0u; i < D; ++i) {
                const uint16_t ref_b = sfpu_bf16_rnd(mv[i] * ir * nw[i]);
                max_abs = std::max(max_abs, std::fabs(nc_math::bf16_to_f32(got[i]) - nc_math::bf16_to_f32(ref_b)));
                max_ulp = std::max(max_ulp, bf16_ulp_diff(got[i], ref_b));
            }
            const bool ok = (max_ulp <= 1u);
            unit_ok &= ok;
            std::printf("  [WIDE_READ mode=0 Prefill 3072] max_abs=%.4e max_ulp=%u %s\n", max_abs, max_ulp,
                        ok ? "PASS" : "FAIL");

            // Decode 2-pass (mode=1 + mode=2) for m_rows in {1, 4, 5} with len=32 (row_rows=2) & m_rows=3 len=64
            const std::pair<uint32_t, uint32_t> dec_cases[] = {{1u, 32u}, {4u, 32u}, {5u, 32u}, {3u, 64u}};
            for (const auto &[mr, len] : dec_cases) {
                const uint32_t row_rows = len >> 4;
                const uint32_t stride_u16 = (mr * len + 63u) & ~63u;
                std::vector<uint16_t> s0(stride_u16, 0u), s1(stride_u16, 0u), s2(stride_u16, 0u);
                std::vector<float> lnw(row_rows == 2u ? 64u : len);
                std::vector<float> inv_rms(32u, 0.0f);
                for (uint32_t m = 0u; m < mr; ++m) {
                    for (uint32_t i = 0u; i < len; ++i) {
                        s0[m * len + i] = nc_math::f32_to_bf16(std::sin(float((m + 1u) * 19u + i * 7u)) * 1.3f);
                        s1[m * len + i] = nc_math::f32_to_bf16(std::cos(float((m + 2u) * 11u + i * 5u)) * 0.9f);
                        s2[m * len + i] = nc_math::f32_to_bf16(std::sin(float((m + 3u) * 23u + i * 3u)) * 0.7f);
                    }
                    inv_rms[m] = 0.5f + 0.17f * float(m);
                }
                for (uint32_t i = 0u; i < len; ++i) {
                    lnw[i] = 0.8f + 0.4f * std::sin(float(i * 9u + 1u));
                    if (row_rows == 2u) {
                        lnw[32u + i] = lnw[i];
                    }
                }
                const uint32_t p_s0 = NC_PF_SCRATCH_ADDR + 0x0000u;
                const uint32_t p_s1 = p_s0 + stride_u16 * 2u;
                const uint32_t p_s2 = p_s1 + stride_u16 * 2u;
                const uint32_t p_mix = NC_PF_SCRATCH_ADDR + 0x4000u;
                const uint32_t p_rsq = NC_PF_SCRATCH_ADDR + 0x6000u;
                const uint32_t p_nw = NC_PF_SCRATCH_ADDR + 0xA000u;
                const uint32_t p_ir = NC_PF_SCRATCH_ADDR + 0xB000u;
                const uint32_t p_out = NC_PF_SCRATCH_ADDR + 0xC000u;
                sess.write_l1(0u, root, p_s0, reinterpret_cast<const uint8_t *>(s0.data()), stride_u16 * 2u);
                sess.write_l1(0u, root, p_s1, reinterpret_cast<const uint8_t *>(s1.data()), stride_u16 * 2u);
                sess.write_l1(0u, root, p_s2, reinterpret_cast<const uint8_t *>(s2.data()), stride_u16 * 2u);
                sess.write_l1(0u, root, p_nw, reinterpret_cast<const uint8_t *>(lnw.data()), lnw.size() * 4u);
                sess.write_l1(0u, root, p_ir, reinterpret_cast<const uint8_t *>(inv_rms.data()), 128u);

                vd = NcVecOpDesc{};
                vd.mode = 1u;
                vd.n_rows = mr * row_rows;
                vd.src0_l1 = p_s0;
                vd.src1_l1 = p_s1;
                vd.src2_l1 = p_s2;
                vd.out0_l1 = p_mix;
                vd.out1_l1 = p_rsq;
                vd.p0_bits = nc_math::f2u(alpha[0]);
                vd.p1_bits = nc_math::f2u(alpha[1]);
                vd.p2_bits = nc_math::f2u(alpha[2]);
                exec_vec(NC_PF_TRISC_SFPU_WIDE_READ, vd);

                std::vector<float> got_rsq(mr * row_rows * 16u);
                sess.read_l1(0u, root, p_rsq, reinterpret_cast<uint8_t *>(got_rsq.data()), got_rsq.size() * 4u);

                vd = NcVecOpDesc{};
                vd.mode = 2u;
                vd.n_rows = mr * row_rows;
                vd.count = mr;
                vd.stride0 = row_rows;
                vd.src0_l1 = p_mix;
                vd.src3_l1 = p_nw;
                vd.aux_l1 = p_ir;
                vd.out0_l1 = p_out;
                exec_vec(NC_PF_TRISC_SFPU_WIDE_READ, vd);

                std::vector<uint16_t> got_o(mr * len);
                sess.read_l1(0u, root, p_out, reinterpret_cast<uint8_t *>(got_o.data()), mr * len * 2u);

                float max_sq_err = 0.0f;
                uint32_t max_o_ulp = 0u;
                for (uint32_t m = 0u; m < mr; ++m) {
                    float ref_sq = 0.0f;
                    float got_sq = 0.0f;
                    for (uint32_t rr = 0u; rr < row_rows; ++rr) {
                        got_sq += got_rsq[(m * row_rows + rr) * 16u];
                    }
                    for (uint32_t i = 0u; i < len; ++i) {
                        const float vr = alpha[0] * nc_math::bf16_to_f32(s0[m * len + i]) +
                                         alpha[1] * nc_math::bf16_to_f32(s1[m * len + i]) +
                                         alpha[2] * nc_math::bf16_to_f32(s2[m * len + i]);
                        const float v = nc_math::bf16_to_f32(sfpu_bf16_rnd(vr));
                        ref_sq += v * v;
                        const uint16_t ref_b = sfpu_bf16_rnd(v * inv_rms[m] * lnw[i]);
                        max_o_ulp = std::max(max_o_ulp, bf16_ulp_diff(got_o[m * len + i], ref_b));
                    }
                    max_sq_err = std::max(max_sq_err, std::fabs(got_sq - ref_sq));
                }
                const bool okd = (max_sq_err < 1e-4f && max_o_ulp <= 1u);
                unit_ok &= okd;
                std::printf("  [WIDE_READ Decode m=%u len=%u] max_sq_err=%.4e max_ulp=%u %s\n", mr, len, max_sq_err,
                            max_o_ulp, okd ? "PASS" : "FAIL");
            }
        }

        // 3. SFPU_WIDE_WRITE (3-stream in-place, including odd m_rows=1 & m_rows=5 with padded 128B stride)
        {
            const float r_f[3] = {0.95f, 0.92f, 0.98f};
            const float w_f[3] = {1.25f, 0.75f, 1.50f};
            for (const uint32_t mr : {1u, 5u}) {
                constexpr uint32_t len = 32u;
                const uint32_t stride_u16 = (mr * len + 63u) & ~63u;
                std::vector<uint16_t> u(stride_u16, 0u), r[3];
                for (uint32_t s = 0u; s < 3u; ++s) {
                    r[s].assign(stride_u16, 0u);
                    for (uint32_t i = 0u; i < mr * len; ++i) {
                        r[s][i] = nc_math::f32_to_bf16(std::sin(float((s + 1u) * 31u + i * 5u)) * 1.4f);
                    }
                }
                for (uint32_t i = 0u; i < mr * len; ++i) {
                    u[i] = nc_math::f32_to_bf16(std::cos(float(i * 17u + 3u)) * 0.9f);
                }
                const uint32_t p_u = NC_PF_SCRATCH_ADDR + 0x0000u;
                const uint32_t p_r0 = NC_PF_SCRATCH_ADDR + 0x2000u;
                const uint32_t p_r1 = p_r0 + stride_u16 * 2u;
                const uint32_t p_r2 = p_r1 + stride_u16 * 2u;
                sess.write_l1(0u, root, p_u, reinterpret_cast<const uint8_t *>(u.data()), stride_u16 * 2u);
                sess.write_l1(0u, root, p_r0, reinterpret_cast<const uint8_t *>(r[0].data()), stride_u16 * 2u);
                sess.write_l1(0u, root, p_r1, reinterpret_cast<const uint8_t *>(r[1].data()), stride_u16 * 2u);
                sess.write_l1(0u, root, p_r2, reinterpret_cast<const uint8_t *>(r[2].data()), stride_u16 * 2u);

                NcVecOpDesc vd{};
                vd.mode = 0u;
                vd.n_rows = mr * 2u;
                vd.src0_l1 = p_u;
                vd.src1_l1 = p_r0;
                vd.src2_l1 = p_r1;
                vd.src3_l1 = p_r2;
                vd.p0_bits = nc_math::f2u(r_f[0]);
                vd.p1_bits = nc_math::f2u(w_f[0]);
                vd.p2_bits = nc_math::f2u(r_f[1]);
                vd.p3_bits = nc_math::f2u(w_f[1]);
                vd.p4_bits = nc_math::f2u(r_f[2]);
                vd.p5_bits = nc_math::f2u(w_f[2]);
                exec_vec(NC_PF_TRISC_SFPU_WIDE_WRITE, vd);

                uint32_t max_ulp = 0u;
                const uint32_t p_rs[3] = {p_r0, p_r1, p_r2};
                for (uint32_t s = 0u; s < 3u; ++s) {
                    std::vector<uint16_t> got(mr * len);
                    sess.read_l1(0u, root, p_rs[s], reinterpret_cast<uint8_t *>(got.data()), mr * len * 2u);
                    for (uint32_t i = 0u; i < mr * len; ++i) {
                        const uint16_t ref_b = nc_math::f32_to_bf16(r_f[s] * nc_math::bf16_to_f32(r[s][i]) +
                                                                    w_f[s] * nc_math::bf16_to_f32(u[i]));
                        max_ulp = std::max(max_ulp, bf16_ulp_diff(got[i], ref_b));
                    }
                }
                const bool okw = (max_ulp <= 1u);
                unit_ok &= okw;
                std::printf("  [WIDE_WRITE m=%u len=32 3-stream] max_ulp=%u %s\n", mr, max_ulp, okw ? "PASS" : "FAIL");
            }
        }

        // 4. SFPU_MOE_ROUTER (512 FP32 logits + rbias -> scores & keys + exact top-10 match)
        {
            std::vector<float> logits(512u), rbias(512u), got_s(512u), got_k(512u);
            for (uint32_t e = 0u; e < 512u; ++e) {
                logits[e] = -15.0f + 30.0f * (float((e * 131u) % 512u) / 511.0f);
                rbias[e] = 0.05f * std::sin(float(e * 17u + 3u));
            }
            const uint32_t a_lg = NC_PF_SCRATCH_ADDR + 0x0000u;
            const uint32_t a_rb = NC_PF_SCRATCH_ADDR + 0x1000u;
            const uint32_t a_sc = NC_PF_SCRATCH_ADDR + 0x2000u;
            const uint32_t a_ky = NC_PF_SCRATCH_ADDR + 0x3000u;
            sess.write_l1(0u, root, a_lg, reinterpret_cast<const uint8_t *>(logits.data()), 2048u);
            sess.write_l1(0u, root, a_rb, reinterpret_cast<const uint8_t *>(rbias.data()), 2048u);
            NcVecOpDesc vd{};
            vd.mode = 0u;
            vd.n_rows = 32u;
            vd.src0_l1 = a_lg;
            vd.src1_l1 = a_rb;
            vd.out0_l1 = a_sc;
            vd.out1_l1 = a_ky;
            exec_vec(NC_PF_TRISC_SFPU_MOE_ROUTER, vd);
            sess.read_l1(0u, root, a_sc, reinterpret_cast<uint8_t *>(got_s.data()), 2048u);
            sess.read_l1(0u, root, a_ky, reinterpret_cast<uint8_t *>(got_k.data()), 2048u);

            float max_se = 0.0f, max_ke = 0.0f;
            for (uint32_t e = 0u; e < 512u; ++e) {
                const float rs = 1.0f / (1.0f + std::exp(-logits[e]));
                const float rk = rs + rbias[e];
                max_se = std::max(max_se, std::fabs(got_s[e] - rs));
                max_ke = std::max(max_ke, std::fabs(got_k[e] - rk));
            }
            const bool okr = (max_se < 2e-6f && max_ke < 2e-6f);
            unit_ok &= okr;
            std::printf("  [MOE_ROUTER 512 experts] max|dS|=%.4e max|dK|=%.4e %s\n", max_se, max_ke,
                        okr ? "PASS" : "FAIL");
        }

        // 5. SFPU_REDUCE_NORM (mode=0 10-slot FP32 sum + mode=1 BF16+RMSNorm+slice for all 4 chips)
        {
            std::vector<float> slots(10u * 768u), ref_sum(768u, 0.0f), got_sum(768u);
            for (uint32_t k = 0u; k < 10u; ++k) {
                for (uint32_t i = 0u; i < 768u; ++i) {
                    const float v = std::sin(float((k + 1u) * 41u + i * 7u)) * 0.6f;
                    slots[k * 768u + i] = v;
                    ref_sum[i] += v;
                }
            }
            const uint32_t a_sl = NC_PF_SCRATCH_ADDR + 0x0000u;
            const uint32_t a_acc = NC_PF_SCRATCH_ADDR + 0x8000u;
            sess.write_l1(0u, root, a_sl, reinterpret_cast<const uint8_t *>(slots.data()), slots.size() * 4u);
            NcVecOpDesc vd{};
            vd.mode = 0u;
            vd.n_rows = 48u;
            vd.count = 10u;
            vd.src0_l1 = a_sl;
            vd.stride0 = 3072u;
            vd.out0_l1 = a_acc;
            exec_vec(NC_PF_TRISC_SFPU_REDUCE_NORM, vd);
            sess.read_l1(0u, root, a_acc, reinterpret_cast<uint8_t *>(got_sum.data()), 3072u);
            float max_de = 0.0f;
            for (uint32_t i = 0u; i < 768u; ++i) {
                max_de = std::max(max_de, std::fabs(got_sum[i] - ref_sum[i]));
            }
            const bool ok0 = (max_de < 1e-6f);
            unit_ok &= ok0;
            std::printf("  [REDUCE_NORM mode=0 10x768 FP32] max|d|=%.4e %s\n", max_de, ok0 ? "PASS" : "FAIL");

            // mode=1 across all 4 chip slices (192 cols each)
            std::vector<float> ln_w(768u), bf(768u);
            double sq = 0.0;
            for (uint32_t i = 0u; i < 768u; ++i) {
                ln_w[i] = 0.7f + 0.5f * std::cos(float(i * 13u + 1u));
                bf[i] = nc_math::bf16_to_f32(nc_math::f32_to_bf16(ref_sum[i]));
                sq += double(bf[i]) * double(bf[i]);
            }
            const float ir = 1.0f / std::sqrt(float(sq) / 768.0f + 1e-5f);
            const uint32_t a_lw = NC_PF_SCRATCH_ADDR + 0xA000u;
            const uint32_t a_so = NC_PF_SCRATCH_ADDR + 0xB000u;
            const uint32_t a_ax = NC_PF_SCRATCH_ADDR + 0xB400u;
            sess.write_l1(0u, root, a_lw, reinterpret_cast<const uint8_t *>(ln_w.data()), 3072u);
            uint32_t max_ulp = 0u;
            for (uint32_t chp = 0u; chp < 4u; ++chp) {
                vd = NcVecOpDesc{};
                vd.mode = 1u;
                vd.n_rows = 48u;
                vd.src0_l1 = a_acc;
                vd.src1_l1 = a_lw;
                vd.out0_l1 = a_so;
                vd.aux_l1 = a_ax;
                vd.stride0 = chp * 12u;
                vd.stride1 = 12u;
                vd.p0_bits = nc_math::f2u(1.0f / 768.0f);
                vd.p1_bits = nc_math::f2u(1e-5f);
                exec_vec(NC_PF_TRISC_SFPU_REDUCE_NORM, vd);
                std::vector<uint16_t> got_sl(192u);
                sess.read_l1(0u, root, a_so, reinterpret_cast<uint8_t *>(got_sl.data()), 384u);
                for (uint32_t i = 0u; i < 192u; ++i) {
                    const uint16_t ref_b = nc_math::f32_to_bf16(bf[chp * 192u + i] * ir * ln_w[chp * 192u + i]);
                    max_ulp = std::max(max_ulp, bf16_ulp_diff(got_sl[i], ref_b));
                }
            }
            const bool ok1 = (max_ulp <= 1u);
            unit_ok &= ok1;
            std::printf("  [REDUCE_NORM mode=1 4x192 BF16] max_ulp=%u %s\n", max_ulp, ok1 ? "PASS" : "FAIL");
        }

        // 6. SFPU_AR_SUM (mode=0 4-way BF16, mode=1 4-way FP32, mode=2 2-way BF16 in-place; 256 rows = multi-chunk!)
        {
            constexpr uint32_t N = 4096u; // 256 rows -> tests 192 + 64 chunking!
            std::vector<uint16_t> b[4];
            std::vector<float> f[4];
            for (uint32_t c = 0u; c < 4u; ++c) {
                b[c].resize(N);
                f[c].resize(N);
                for (uint32_t i = 0u; i < N; ++i) {
                    f[c][i] = std::sin(float((c + 1u) * 19u + i * 7u)) * 1.2f;
                    b[c][i] = nc_math::f32_to_bf16(f[c][i]);
                }
                sess.write_l1(0u, root, NC_PF_SCRATCH_ADDR + c * 0x4000u, reinterpret_cast<const uint8_t *>(b[c].data()),
                              N * 2u);
            }
            NcVecOpDesc vd{};
            vd.mode = 0u;
            vd.n_rows = 256u;
            vd.src0_l1 = NC_PF_SCRATCH_ADDR + 0x0000u;
            vd.src1_l1 = NC_PF_SCRATCH_ADDR + 0x4000u;
            vd.src2_l1 = NC_PF_SCRATCH_ADDR + 0x8000u;
            vd.src3_l1 = NC_PF_SCRATCH_ADDR + 0xC000u;
            vd.out0_l1 = NC_PF_SCRATCH_ADDR + 0x10000u;
            exec_vec(NC_PF_TRISC_SFPU_AR_SUM, vd);
            std::vector<uint16_t> got_b(N);
            sess.read_l1(0u, root, vd.out0_l1, reinterpret_cast<uint8_t *>(got_b.data()), N * 2u);
            uint32_t max_u0 = 0u;
            for (uint32_t i = 0u; i < N; ++i) {
                const float s = nc_math::bf16_to_f32(b[0][i]) + nc_math::bf16_to_f32(b[1][i]) +
                                nc_math::bf16_to_f32(b[2][i]) + nc_math::bf16_to_f32(b[3][i]);
                max_u0 = std::max(max_u0, bf16_ulp_diff(got_b[i], nc_math::f32_to_bf16(s)));
            }

            // mode=2 2-way BF16 in-place (out0 == src0)
            vd = NcVecOpDesc{};
            vd.mode = 2u;
            vd.n_rows = 256u;
            vd.src0_l1 = NC_PF_SCRATCH_ADDR + 0x0000u;
            vd.src1_l1 = NC_PF_SCRATCH_ADDR + 0x4000u;
            vd.out0_l1 = NC_PF_SCRATCH_ADDR + 0x0000u;
            exec_vec(NC_PF_TRISC_SFPU_AR_SUM, vd);
            sess.read_l1(0u, root, vd.out0_l1, reinterpret_cast<uint8_t *>(got_b.data()), N * 2u);
            uint32_t max_u2 = 0u;
            for (uint32_t i = 0u; i < N; ++i) {
                const float s = nc_math::bf16_to_f32(b[0][i]) + nc_math::bf16_to_f32(b[1][i]);
                max_u2 = std::max(max_u2, bf16_ulp_diff(got_b[i], nc_math::f32_to_bf16(s)));
            }

            // mode=1 4-way FP32
            for (uint32_t c = 0u; c < 4u; ++c) {
                sess.write_l1(0u, root, NC_PF_SCRATCH_ADDR + c * 0x4000u, reinterpret_cast<const uint8_t *>(f[c].data()),
                              N * 4u);
            }
            vd = NcVecOpDesc{};
            vd.mode = 1u;
            vd.n_rows = 256u;
            vd.src0_l1 = NC_PF_SCRATCH_ADDR + 0x0000u;
            vd.src1_l1 = NC_PF_SCRATCH_ADDR + 0x4000u;
            vd.src2_l1 = NC_PF_SCRATCH_ADDR + 0x8000u;
            vd.src3_l1 = NC_PF_SCRATCH_ADDR + 0xC000u;
            vd.out0_l1 = NC_PF_SCRATCH_ADDR + 0x10000u;
            exec_vec(NC_PF_TRISC_SFPU_AR_SUM, vd);
            std::vector<float> got_f(N);
            sess.read_l1(0u, root, vd.out0_l1, reinterpret_cast<uint8_t *>(got_f.data()), N * 4u);
            float max_df = 0.0f;
            for (uint32_t i = 0u; i < N; ++i) {
                const float s = f[0][i] + f[1][i] + f[2][i] + f[3][i];
                max_df = std::max(max_df, std::fabs(got_f[i] - s));
            }
            const bool oka = (max_u0 <= 1u && max_u2 <= 1u && max_df < 1e-6f);
            unit_ok &= oka;
            std::printf("  [AR_SUM 256r] m0_ulp=%u m2_ulp=%u m1_max|d|=%.4e %s\n", max_u0, max_u2, max_df,
                        oka ? "PASS" : "FAIL");
        }

        // 7. MVMUL16 fused act_mode=1 (clamped_relu2->BF16), act_mode=2 (row_scale->FP32), act_mode=3 (RNE BF16)
        //    tested for BOTH m_rows=1 (row1) AND m_rows=10 (2 row-groups!)
        {
            constexpr uint32_t K = 64u;
            constexpr uint32_t k_tiles = K >> 4;
            std::vector<float> w_rows(16u * K);
            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                for (uint32_t k = 0u; k < K; ++k) {
                    w_rows[oc * K + k] = std::sin(float((oc + 1u) * 23u + k * 11u)) * 0.65f;
                }
            }
            std::vector<uint8_t> w_strip(K * 17u);
            nc::pack_bfp8_strip_chunked(w_rows.data(), K, w_strip.data());
            std::vector<float> w_deq(16u * K);
            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                nc::unpack_bfp8_strip_row(w_strip.data(), K, oc, w_deq.data() + oc * K);
            }
            sess.write_l1(0u, root, NC_PF_W_RING_ADDR, w_strip.data(), w_strip.size());

            for (const uint32_t mr : {1u, 10u}) {
                const uint32_t rg = (mr == 1u) ? 1u : ((mr + 7u) >> 3);
                std::vector<uint16_t> x_rm(mr * K);
                std::vector<float> scales(32u, 0.0f);
                for (uint32_t m = 0u; m < mr; ++m) {
                    scales[m] = (m & 1u ? -1.0f : 1.0f) * (0.25f + 0.13f * float(m));
                    for (uint32_t k = 0u; k < K; ++k) {
                        x_rm[m * K + k] = nc_math::f32_to_bf16(std::cos(float((m + 1u) * 17u + k * 5u)) * 1.1f);
                    }
                }
                // Tile X into NC_PF_X_ACT_ADDR
                std::vector<uint16_t> x_tiled;
                if (mr == 1u) {
                    x_tiled = x_rm;
                } else {
                    x_tiled.assign(rg * k_tiles * 128u, 0u);
                    for (uint32_t gi = 0u; gi < rg; ++gi) {
                        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                            for (uint32_t lr = 0u; lr < 8u; ++lr) {
                                const uint32_t r = gi * 8u + lr;
                                if (r < mr) {
                                    std::memcpy(&x_tiled[(gi * k_tiles + kt) * 128u + lr * 16u],
                                                &x_rm[r * K + (kt << 4)], 32u);
                                }
                            }
                        }
                    }
                }
                sess.write_l1(0u, root, NC_PF_X_ACT_ADDR, reinterpret_cast<const uint8_t *>(x_tiled.data()),
                              x_tiled.size() * 2u);

                std::vector<float> dot_ref(mr * 16u, 0.0f);
                for (uint32_t m = 0u; m < mr; ++m) {
                    for (uint32_t oc = 0u; oc < 16u; ++oc) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            acc += double(nc_math::bf16_to_f32(x_rm[m * K + k])) * double(w_deq[oc * K + k]);
                        }
                        dot_ref[m * 16u + oc] = float(acc);
                    }
                }

                std::vector<float> got_am0(mr * 16u, 0.0f);
                for (const uint32_t am : {0u, 1u, 2u, 3u}) {
                    NcDecMailbox mb{};
                    mb.cmd = NC_WCMD_MVMUL;
                    mb.num_strips = 1u;
                    mb.k_tiles = k_tiles;
                    mb.wfmt = NC_WFMT_BFP8;
                    mb.m_rows = mr;
                    mb.row_groups = rg;
                    mb.x_grp_bytes = k_tiles * 256u;
                    mb.out_mode = 0u;
                    mb.act_mode = am;
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        mb.row_scale[j] = scales[j];
                    }
                    mb.w_ready = 1u;
                    sess.write_l1(0u, root, NC_DEC_MB_ADDR, reinterpret_cast<const uint8_t *>(&mb), sizeof(mb));
                    exec_unit_op(NC_PF_TRISC_MVMUL16_RUN);

                    if (am == 0u) {
                        sess.read_l1(0u, root, NC_PF_OUT_RING_ADDR, reinterpret_cast<uint8_t *>(got_am0.data()),
                                     mr * 64u);
                        float max_e = 0.0f;
                        for (uint32_t i = 0u; i < mr * 16u; ++i) {
                            max_e = std::max(max_e, std::fabs(got_am0[i] - dot_ref[i]));
                        }
                        const bool okm = (max_e < 2.5e-2f);
                        unit_ok &= okm;
                        std::printf("  [MVMUL16 m=%u act_mode=0 FP32] max|d|=%.4e %s\n", mr, max_e,
                                    okm ? "PASS" : "FAIL");
                    } else if (am == 2u) {
                        std::vector<float> got(mr * 16u);
                        sess.read_l1(0u, root, NC_PF_OUT_RING_ADDR, reinterpret_cast<uint8_t *>(got.data()),
                                     mr * 64u);
                        float max_e = 0.0f;
                        float max_scale_e = 0.0f;
                        for (uint32_t m = 0u; m < mr; ++m) {
                            const float sc = scales[m];
                            const float denom = std::max(1.0f, std::fabs(sc));
                            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                const float ref = dot_ref[m * 16u + oc] * sc;
                                max_e = std::max(max_e, std::fabs(got[m * 16u + oc] - ref) / denom);
                                max_scale_e = std::max(max_scale_e,
                                                       std::fabs(got[m * 16u + oc] - got_am0[m * 16u + oc] * sc));
                            }
                        }
                        const bool okm = (max_e < 2.5e-2f && max_scale_e < 1e-5f);
                        unit_ok &= okm;
                        std::printf("  [MVMUL16 m=%u act_mode=2 row_scale] max|d|/scale=%.4e fused_err=%.4e %s\n", mr,
                                    max_e, max_scale_e, okm ? "PASS" : "FAIL");
                    } else {
                        std::vector<uint16_t> got(mr * 16u);
                        sess.read_l1(0u, root, NC_PF_OUT_RING_ADDR, reinterpret_cast<uint8_t *>(got.data()),
                                     mr * 32u);
                        float max_e = 0.0f;
                        for (uint32_t m = 0u; m < mr; ++m) {
                            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                const float rv =
                                    (am == 1u) ? nc_math::clamped_relu2(dot_ref[m * 16u + oc]) : dot_ref[m * 16u + oc];
                                const float ref_b = nc_math::bf16_to_f32(nc_math::f32_to_bf16(rv));
                                max_e = std::max(max_e, std::fabs(nc_math::bf16_to_f32(got[m * 16u + oc]) - ref_b));
                            }
                        }
                        const bool okm = (max_e < (am == 1u ? 0.15f : 0.05f));
                        unit_ok &= okm;
                        std::printf("  [MVMUL16 m=%u act_mode=%u BF16] max|d|=%.4e %s\n", mr, am, max_e,
                                    okm ? "PASS" : "FAIL");
                    }
                }
            }
        }
        // Track A: Verify NC_PF_TRISC_MOE_GEMM (single-unpack-W SrcA reuse across rg=1,3,12, BFP8+BFP4,
        // act_mode=0/1/2, out_mode=0/1, 4 strips exercising double-buffered Dst halves 0 & 1!).
        {
            constexpr uint32_t K = 128u;
            constexpr uint32_t k_tiles = K / 16u;
            constexpr uint32_t n_strips = 4u;
            for (const uint32_t wfmt : {NC_WFMT_BFP8, NC_WFMT_BFP4}) {
                const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
                const uint32_t strip_b = k_tiles * tile_b;
                std::vector<float> w_deq(n_strips * 16u * K, 0.0f);
                for (uint32_t s = 0u; s < n_strips; ++s) {
                    std::vector<float> w_rows(16u * K);
                    for (uint32_t oc = 0u; oc < 16u; ++oc) {
                        for (uint32_t k = 0u; k < K; ++k) {
                            w_rows[oc * K + k] = std::sin(float((s * 16u + oc + 1u) * 19u + k * 7u)) * 0.55f;
                        }
                    }
                    std::vector<uint8_t> w_strip(strip_b);
                    if (wfmt == NC_WFMT_BFP4) {
                        nc::pack_bfp4_strip_chunked(w_rows.data(), K, w_strip.data());
                        const uint8_t *e_ptr = w_strip.data();
                        const uint8_t *d_ptr = e_ptr + k_tiles * 16u;
                        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                const uint8_t e = e_ptr[kt * 16u + oc];
                                const uint8_t *row_d = d_ptr + (kt * 16u + oc) * 8u;
                                for (uint32_t k0 = 0u; k0 < 16u; ++k0) {
                                    const uint8_t b = row_d[k0 >> 1];
                                    const uint8_t nib = (k0 & 1u) ? (b >> 4) : (b & 0xFu);
                                    float v = 0.0f;
                                    if (e != 0u && (nib & 7u) != 0u) {
                                        const float sgn = (nib & 8u) ? -1.0f : 1.0f;
                                        v = sgn * std::ldexp(float(nib & 7u), int(e) - 127 - 2);
                                    }
                                    w_deq[(s * 16u + oc) * K + kt * 16u + k0] = v;
                                }
                            }
                        }
                    } else {
                        nc::pack_bfp8_strip_chunked(w_rows.data(), K, w_strip.data());
                        for (uint32_t oc = 0u; oc < 16u; ++oc) {
                            nc::unpack_bfp8_strip_row(w_strip.data(), K, oc, w_deq.data() + (s * 16u + oc) * K);
                        }
                    }
                    sess.write_l1(0u, root, NC_PF_W_RING_ADDR + s * NC_DEC_W_RING_STRIDE, w_strip.data(), strip_b);
                }

                for (const uint32_t mr : {8u, 24u, 96u, 128u}) {
                    const uint32_t rg = (mr + 7u) >> 3;
                    std::vector<uint16_t> x_rm(mr * K);
                    std::vector<float> scales(rg * 8u, 0.0f);
                    for (uint32_t m = 0u; m < mr; ++m) {
                        scales[m] = (m & 1u ? -1.0f : 1.0f) * (0.20f + 0.017f * float(m));
                        for (uint32_t k = 0u; k < K; ++k) {
                            x_rm[m * K + k] = nc_math::f32_to_bf16(std::cos(float((m + 1u) * 13u + k * 5u)) * 0.9f);
                        }
                    }
                    // X layout: [q = 0..k_tiles/4 - 1][g = 0..rg - 1][sub = 0..3][8x16 BF16]
                    std::vector<uint16_t> x_tiled((k_tiles / 4u) * rg * 4u * 128u, 0u);
                    for (uint32_t q = 0u; q < (k_tiles / 4u); ++q) {
                        for (uint32_t gi = 0u; gi < rg; ++gi) {
                            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                                const uint32_t kt = q * 4u + sub;
                                for (uint32_t lr = 0u; lr < 8u; ++lr) {
                                    const uint32_t r = gi * 8u + lr;
                                    if (r < mr) {
                                        std::memcpy(&x_tiled[((q * rg + gi) * 4u + sub) * 128u + lr * 16u],
                                                    &x_rm[r * K + kt * 16u], 32u);
                                    }
                                }
                            }
                        }
                    }
                    sess.write_l1(0u, root, NC_PF_X_ACT_ADDR, reinterpret_cast<const uint8_t *>(x_tiled.data()),
                                  x_tiled.size() * 2u);
                    const uint32_t scales_l1 = NC_PF_EXTRA_ADDR;
                    sess.write_l1(0u, root, scales_l1, reinterpret_cast<const uint8_t *>(scales.data()),
                                  scales.size() * 4u);

                    std::vector<float> dot_ref(n_strips * mr * 16u, 0.0f);
                    for (uint32_t s = 0u; s < n_strips; ++s) {
                        for (uint32_t m = 0u; m < mr; ++m) {
                            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                double acc = 0.0;
                                for (uint32_t k = 0u; k < K; ++k) {
                                    acc += double(nc_math::bf16_to_f32(x_rm[m * K + k])) *
                                           double(w_deq[(s * 16u + oc) * K + k]);
                                }
                                dot_ref[(s * mr + m) * 16u + oc] = float(acc);
                            }
                        }
                    }

                    // Test (act_mode=0, out_mode=0), (act_mode=1, out_mode=1), (act_mode=2, out_mode=0),
                    // and (act_mode=4, out_mode=0: row_scale + RNE BF16 ExpOut!)
                    struct Case {
                        uint32_t am;
                        uint32_t om;
                    };
                    for (const Case tc : std::vector<Case>{{0u, 0u}, {1u, 1u}, {2u, 0u}, {4u, 0u}}) {
                        NcPfMoeGemmDesc d{};
                        d.num_strips = n_strips;
                        d.k_tiles = k_tiles;
                        d.wfmt = wfmt;
                        d.m_rows = mr;
                        d.rg = rg;
                        d.act_mode = tc.am;
                        d.out_mode = tc.om;
                        d.x_l1_base = NC_PF_X_ACT_ADDR;
                        d.out_l1_base = NC_PF_SCRATCH_ADDR;
                        d.out_s_stride = n_strips;
                        d.scales_l1 = scales_l1;
                        d.w_ring_base = NC_PF_W_RING_ADDR;
                        d.w_ready = n_strips;
                        sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&d), sizeof(d));
                        exec_unit_op(NC_PF_TRISC_MOE_GEMM);

                        float max_e = 0.0f;
                        if (tc.am == 1u) {
                            std::vector<uint16_t> got(n_strips * rg * 128u);
                            sess.read_l1(0u, root, NC_PF_SCRATCH_ADDR, reinterpret_cast<uint8_t *>(got.data()),
                                         got.size() * 2u);
                            for (uint32_t s = 0u; s < n_strips; ++s) {
                                for (uint32_t gi = 0u; gi < rg; ++gi) {
                                    const uint32_t base_u16 = (((s >> 2) * rg + gi) * 4u + (s & 3u)) * 128u;
                                    for (uint32_t lr = 0u; lr < 8u; ++lr) {
                                        const uint32_t m = gi * 8u + lr;
                                        for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                            const float rv = nc_math::clamped_relu2(dot_ref[(s * mr + m) * 16u + oc]);
                                            const float ref_b = nc_math::bf16_to_f32(nc_math::f32_to_bf16(rv));
                                            const float gv = nc_math::bf16_to_f32(got[base_u16 + lr * 16u + oc]);
                                            max_e = std::max(max_e, std::fabs(gv - ref_b));
                                        }
                                    }
                                }
                            }
                            const bool okm = (max_e < 0.15f);
                            unit_ok &= okm;
                            std::printf("  [MOE_GEMM fmt=%u m=%u am=1 om=1] max|d|=%.4e %s\n", wfmt, mr, max_e,
                                        okm ? "PASS" : "FAIL");
                        } else if (tc.am == 4u) {
                            std::vector<uint16_t> got(n_strips * rg * 128u);
                            sess.read_l1(0u, root, NC_PF_SCRATCH_ADDR, reinterpret_cast<uint8_t *>(got.data()),
                                         got.size() * 2u);
                            for (uint32_t s = 0u; s < n_strips; ++s) {
                                for (uint32_t gi = 0u; gi < rg; ++gi) {
                                    const uint32_t base_u16 = (gi * n_strips + s) * 128u;
                                    for (uint32_t lr = 0u; lr < 8u; ++lr) {
                                        const uint32_t m = gi * 8u + lr;
                                        const float sc = scales[m];
                                        const float denom = std::max(1.0f, std::fabs(sc));
                                        for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                            const float ref =
                                                nc_math::bf16_to_f32(nc_math::f32_to_bf16(dot_ref[(s * mr + m) * 16u + oc] * sc));
                                            const float gv = nc_math::bf16_to_f32(got[base_u16 + lr * 16u + oc]);
                                            max_e = std::max(max_e, std::fabs(gv - ref) / denom);
                                        }
                                    }
                                }
                            }
                            const bool okm = (max_e < 4.5e-2f);
                            unit_ok &= okm;
                            std::printf("  [MOE_GEMM fmt=%u m=%u am=4 om=0 BF16] max|d|=%.4e %s\n", wfmt, mr, max_e,
                                        okm ? "PASS" : "FAIL");
                        } else {
                            std::vector<float> got(n_strips * rg * 128u);
                            sess.read_l1(0u, root, NC_PF_SCRATCH_ADDR, reinterpret_cast<uint8_t *>(got.data()),
                                         got.size() * 4u);
                            for (uint32_t s = 0u; s < n_strips; ++s) {
                                for (uint32_t gi = 0u; gi < rg; ++gi) {
                                    const uint32_t base_f = (gi * n_strips + s) * 128u;
                                    for (uint32_t lr = 0u; lr < 8u; ++lr) {
                                        const uint32_t m = gi * 8u + lr;
                                        const float sc = (tc.am == 2u) ? scales[m] : 1.0f;
                                        const float denom = std::max(1.0f, std::fabs(sc));
                                        for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                            const float ref = dot_ref[(s * mr + m) * 16u + oc] * sc;
                                            const float gv = got[base_f + lr * 16u + oc];
                                            max_e = std::max(max_e, std::fabs(gv - ref) / denom);
                                        }
                                    }
                                }
                            }
                            const bool okm = (max_e < 2.5e-2f);
                            unit_ok &= okm;
                            std::printf("  [MOE_GEMM fmt=%u m=%u am=%u om=%u] max|d|=%.4e %s\n", wfmt, mr, tc.am, tc.om,
                                        max_e, okm ? "PASS" : "FAIL");
                        }
                    }
                }
            }
        }
        // Track A: Verify NC_PF_TRISC_MOE_GEMM at exact moe_gate dims (K=3072 -> k_tiles=192, m=41 -> rg=6, BFP8)!
        // Exercises multi-chunk first_t = 0, 128 Unpack0+Unpack1 base/ADC reset on ttsim!
        {
            constexpr uint32_t K = 3072u;
            constexpr uint32_t k_tiles = K / 16u;
            constexpr uint32_t n_strips = 4u;
            constexpr uint32_t mr = 41u;
            constexpr uint32_t rg = (mr + 7u) >> 3; // 6
            const uint32_t strip_b = k_tiles * 272u; // 52,224 B
            std::vector<float> w_deq(n_strips * 16u * K, 0.0f);
            for (uint32_t s = 0u; s < n_strips; ++s) {
                std::vector<float> w_rows(16u * K);
                for (uint32_t oc = 0u; oc < 16u; ++oc) {
                    for (uint32_t k = 0u; k < K; ++k) {
                        w_rows[oc * K + k] = std::sin(float((s * 16u + oc + 1u) * 11u + k * 3u)) * 0.25f;
                    }
                }
                std::vector<uint8_t> w_strip(strip_b);
                nc::pack_bfp8_strip_chunked(w_rows.data(), K, w_strip.data());
                for (uint32_t oc = 0u; oc < 16u; ++oc) {
                    nc::unpack_bfp8_strip_row(w_strip.data(), K, oc, w_deq.data() + (s * 16u + oc) * K);
                }
                sess.write_l1(0u, root, NC_PF_W_RING_ADDR + s * NC_DEC_W_RING_STRIDE, w_strip.data(), strip_b);
            }
            std::vector<uint16_t> x_rm(mr * K);
            for (uint32_t m = 0u; m < mr; ++m) {
                for (uint32_t k = 0u; k < K; ++k) {
                    x_rm[m * K + k] = nc_math::f32_to_bf16(std::cos(float((m + 1u) * 7u + k * 5u)) * 0.4f);
                }
            }
            std::vector<uint16_t> x_tiled((k_tiles / 4u) * rg * 4u * 128u, 0u);
            for (uint32_t q = 0u; q < (k_tiles / 4u); ++q) {
                for (uint32_t gi = 0u; gi < rg; ++gi) {
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const uint32_t kt = q * 4u + sub;
                        for (uint32_t lr = 0u; lr < 8u; ++lr) {
                            const uint32_t r = gi * 8u + lr;
                            if (r < mr) {
                                std::memcpy(&x_tiled[((q * rg + gi) * 4u + sub) * 128u + lr * 16u],
                                            &x_rm[r * K + kt * 16u], 32u);
                            }
                        }
                    }
                }
            }
            sess.write_l1(0u, root, NC_PF_X_ACT_ADDR, reinterpret_cast<const uint8_t *>(x_tiled.data()),
                          x_tiled.size() * 2u);
            NcPfMoeGemmDesc d{};
            d.num_strips = n_strips;
            d.k_tiles = k_tiles;
            d.wfmt = NC_WFMT_BFP8;
            d.m_rows = mr;
            d.rg = rg;
            d.act_mode = 0u;
            d.out_mode = 0u;
            d.x_l1_base = NC_PF_X_ACT_ADDR;
            d.out_l1_base = NC_PF_OUT_RING_ADDR;
            d.out_s_stride = 8u;
            d.w_ring_base = NC_PF_W_RING_ADDR;
            d.w_ready = n_strips;
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&d), sizeof(d));
            exec_unit_op(NC_PF_TRISC_MOE_GEMM);

            std::vector<float> got(rg * 8u * 128u);
            sess.read_l1(0u, root, NC_PF_OUT_RING_ADDR, reinterpret_cast<uint8_t *>(got.data()), got.size() * 4u);
            float max_e = 0.0f;
            for (uint32_t s = 0u; s < n_strips; ++s) {
                for (uint32_t m = 0u; m < mr; ++m) {
                    const uint32_t gi = m >> 3;
                    const uint32_t lr = m & 7u;
                    for (uint32_t oc = 0u; oc < 16u; ++oc) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < K; ++k) {
                            acc += double(nc_math::bf16_to_f32(x_rm[m * K + k])) *
                                   double(w_deq[(s * 16u + oc) * K + k]);
                        }
                        const float gv = got[(gi * 8u + s) * 128u + lr * 16u + oc];
                        max_e = std::max(max_e, std::fabs(gv - float(acc)));
                    }
                }
            }
            const bool okg = (max_e < 0.05f);
            unit_ok &= okg;
            std::printf("  [MOE_GEMM gate K=3072 m=41 rg=6] max|d|=%.4e %s\n", max_e, okg ? "PASS" : "FAIL");
        }
        // Track A: Verify NC_PF_TRISC_SP_RS_WW (4-chip BF16 sum + 3-stream Wide-Write in-place on 8 KiB block)
        {
            constexpr uint32_t kElems = 4096u;
            std::vector<uint16_t> u[4];
            std::vector<uint16_t> r_in[3];
            for (uint32_t c = 0u; c < 4u; ++c) {
                u[c].resize(kElems);
                for (uint32_t i = 0u; i < kElems; ++i) {
                    u[c][i] = nc_math::f32_to_bf16(std::sin(float((c + 1u) * 31u + i * 3u)) * 0.4f);
                }
            }
            for (uint32_t s = 0u; s < 3u; ++s) {
                r_in[s].resize(kElems);
                for (uint32_t i = 0u; i < kElems; ++i) {
                    r_in[s][i] = nc_math::f32_to_bf16(std::cos(float((s + 1u) * 43u + i * 5u)) * 0.7f);
                }
            }
            const float r_f[3] = {0.875f, 0.50f, 1.125f};
            const float w_f[3] = {0.25f, -0.375f, 0.625f};

            const uint32_t base = NC_PF_SCRATCH_ADDR;
            for (uint32_t c = 0u; c < 4u; ++c) {
                sess.write_l1(0u, root, base + c * 8192u, reinterpret_cast<const uint8_t *>(u[c].data()), 8192u);
            }
            for (uint32_t s = 0u; s < 3u; ++s) {
                sess.write_l1(0u, root, base + (4u + s) * 8192u, reinterpret_cast<const uint8_t *>(r_in[s].data()),
                              8192u);
            }

            NcPfSpDesc d{};
            d.mode = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                d.u_l1[c] = base + c * 8192u;
            }
            for (uint32_t s = 0u; s < 3u; ++s) {
                d.r_l1[s] = base + (4u + s) * 8192u;
                d.p[s * 2u + 0u] = nc_math::f2u(r_f[s]);
                d.p[s * 2u + 1u] = nc_math::f2u(w_f[s]);
            }
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&d), sizeof(d));
            exec_unit_op(NC_PF_TRISC_SP_RS_WW);

            float max_e = 0.0f;
            for (uint32_t s = 0u; s < 3u; ++s) {
                std::vector<uint16_t> got(kElems);
                sess.read_l1(0u, root, base + (4u + s) * 8192u, reinterpret_cast<uint8_t *>(got.data()), 8192u);
                for (uint32_t i = 0u; i < kElems; ++i) {
                    const float sum = ((nc_math::bf16_to_f32(u[0][i]) + nc_math::bf16_to_f32(u[1][i])) +
                                       nc_math::bf16_to_f32(u[2][i])) +
                                      nc_math::bf16_to_f32(u[3][i]);
                    const float u_bf = nc_math::bf16_to_f32(nc_math::f32_to_bf16(sum));
                    const float ref_f = r_f[s] * nc_math::bf16_to_f32(r_in[s][i]) + w_f[s] * u_bf;
                    const float ref_b = nc_math::bf16_to_f32(nc_math::f32_to_bf16(ref_f));
                    max_e = std::max(max_e, std::fabs(nc_math::bf16_to_f32(got[i]) - ref_b));
                }
            }
            const bool okm = (max_e <= 1.6e-2f);
            unit_ok &= okm;
            std::printf("  [SP_RS_WW] max|d|=%.4e %s\n", max_e, okm ? "PASS" : "FAIL");
        }
        // Track A: Verify NC_PF_TRISC_SP_WR_BLK (Pass 1: 4-face wide-read + sum_sq; Pass 2: RMSNorm -> A_blk)
        {
            constexpr uint32_t kElems = 4096u;
            std::vector<uint16_t> r_in[3];
            for (uint32_t s = 0u; s < 3u; ++s) {
                r_in[s].resize(kElems);
                for (uint32_t i = 0u; i < kElems; ++i) {
                    r_in[s][i] = nc_math::f32_to_bf16(std::sin(float((s + 1u) * 29u + i * 7u)) * 1.3f);
                }
            }
            const float alpha[3] = {0.6f, -0.35f, 0.85f};
            const uint32_t base = NC_PF_SCRATCH_ADDR;
            for (uint32_t s = 0u; s < 3u; ++s) {
                sess.write_l1(0u, root, base + s * 8192u, reinterpret_cast<const uint8_t *>(r_in[s].data()), 8192u);
            }

            // Pass 1
            NcPfSpDesc d1{};
            d1.mode = 0u;
            for (uint32_t s = 0u; s < 3u; ++s) {
                d1.r_l1[s] = base + s * 8192u;
                d1.p[s] = nc_math::f2u(alpha[s]);
            }
            d1.out0_l1 = base + 3u * 8192u; // h_blk (8 KiB)
            d1.aux_l1 = base + 4u * 8192u;  // sum_sq_blk (4 KiB: row r at aux[r*16])
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&d1), sizeof(d1));
            exec_unit_op(NC_PF_TRISC_SP_WR_BLK);

            std::vector<uint16_t> got_h(kElems);
            std::vector<float> got_ss(64u * 16u);
            sess.read_l1(0u, root, base + 3u * 8192u, reinterpret_cast<uint8_t *>(got_h.data()), 8192u);
            sess.read_l1(0u, root, base + 4u * 8192u, reinterpret_cast<uint8_t *>(got_ss.data()), 4096u);

            std::vector<float> ref_h(kElems);
            std::vector<float> ref_ss(64u, 0.0f);
            std::vector<float> got_h_ss(64u, 0.0f);
            float max_he = 0.0f;
            for (uint32_t f = 0u; f < 4u; ++f) {
                for (uint32_t r = 0u; r < 64u; ++r) {
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        const uint32_t idx = (f * 64u + r) * 16u + col;
                        const float hv = alpha[0] * nc_math::bf16_to_f32(r_in[0][idx]) +
                                         alpha[1] * nc_math::bf16_to_f32(r_in[1][idx]) +
                                         alpha[2] * nc_math::bf16_to_f32(r_in[2][idx]);
                        const float hb = nc_math::bf16_to_f32(nc_math::f32_to_bf16(hv));
                        const float gh = nc_math::bf16_to_f32(got_h[idx]);
                        ref_h[idx] = hb;
                        ref_ss[r] += hb * hb;
                        got_h_ss[r] += gh * gh;
                        max_he = std::max(max_he, std::fabs(gh - hb));
                    }
                }
            }
            float max_sse = 0.0f;
            float max_exact_sse = 0.0f;
            for (uint32_t r = 0u; r < 64u; ++r) {
                max_sse = std::max(max_sse, std::fabs(got_ss[r * 16u] - ref_ss[r]) / std::max(1.0f, ref_ss[r]));
                max_exact_sse =
                    std::max(max_exact_sse, std::fabs(got_ss[r * 16u] - got_h_ss[r]) / std::max(1.0f, got_h_ss[r]));
            }
            const bool ok1 = (max_he <= 2e-2f && max_exact_sse <= 1e-5f && max_sse <= 2e-3f);
            unit_ok &= ok1;
            std::printf("  [SP_WR_BLK pass1] max|dh|=%.4e exact_ss=%.4e ref_ss=%.4e %s\n", max_he, max_exact_sse,
                        max_sse, ok1 ? "PASS" : "FAIL");

            // Pass 2: norm using inv_rms[64] + nw[64] (replicated 4x per face)
            std::vector<float> inv_rms(64u);
            for (uint32_t r = 0u; r < 64u; ++r) {
                inv_rms[r] = 1.0f / std::sqrt(ref_ss[r] / 64.0f + 1e-5f);
            }
            std::vector<float> nw(64u);
            std::vector<float> nw_4r(4u * 64u);
            for (uint32_t f = 0u; f < 4u; ++f) {
                for (uint32_t col = 0u; col < 16u; ++col) {
                    nw[f * 16u + col] = 0.5f + 0.02f * float(f * 16u + col);
                }
                for (uint32_t rep = 0u; rep < 4u; ++rep) {
                    std::memcpy(&nw_4r[(f * 4u + rep) * 16u], &nw[f * 16u], 64u);
                }
            }
            sess.write_l1(0u, root, base + 5u * 8192u, reinterpret_cast<const uint8_t *>(inv_rms.data()), 256u);
            sess.write_l1(0u, root, base + 5u * 8192u + 256u, reinterpret_cast<const uint8_t *>(nw_4r.data()), 1024u);

            NcPfSpDesc d2{};
            d2.mode = 1u;
            d2.src0_l1 = base + 3u * 8192u;          // h_blk
            d2.aux_l1 = base + 5u * 8192u;           // inv_rms[64]
            d2.src1_l1 = base + 5u * 8192u + 256u;   // nw_4r[4][4][16]
            d2.out0_l1 = base + 6u * 8192u;          // A_blk out
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&d2), sizeof(d2));
            exec_unit_op(NC_PF_TRISC_SP_WR_BLK);

            std::vector<uint16_t> got_a(kElems);
            sess.read_l1(0u, root, base + 6u * 8192u, reinterpret_cast<uint8_t *>(got_a.data()), 8192u);
            float max_ae = 0.0f;
            for (uint32_t f = 0u; f < 4u; ++f) {
                for (uint32_t r = 0u; r < 64u; ++r) {
                    for (uint32_t col = 0u; col < 16u; ++col) {
                        const uint32_t idx = (f * 64u + r) * 16u + col;
                        const float h_in = nc_math::bf16_to_f32(got_h[idx]);
                        const float ref_a = nc_math::bf16_to_f32(nc_math::f32_to_bf16((h_in * inv_rms[r]) * nw[f * 16u + col]));
                        max_ae = std::max(max_ae, std::fabs(nc_math::bf16_to_f32(got_a[idx]) - ref_a));
                    }
                }
            }
            const bool ok2 = (max_ae <= 2e-2f);
            unit_ok &= ok2;
            std::printf("  [SP_WR_BLK pass2] max|da|=%.4e %s\n", max_ae, ok2 ? "PASS" : "FAIL");

            // Pass 2 SFPU (mode=2): 48 blocks of 64 FP32 sum_sq -> 64 FP32 inv_rms = rsqrt(sum/3072 + 1e-5)!
            {
                constexpr uint32_t kNBlk = 48u;
                std::vector<float> ss_in(kNBlk * 64u);
                std::vector<float> ref_ir(64u, 0.0f);
                for (uint32_t b = 0u; b < kNBlk; ++b) {
                    for (uint32_t r = 0u; r < 64u; ++r) {
                        const float v = 0.2f + 0.07f * float((b * 13u + r * 5u) % 97u);
                        ss_in[b * 64u + r] = v;
                        ref_ir[r] += v;
                    }
                }
                for (uint32_t r = 0u; r < 64u; ++r) {
                    ref_ir[r] = 1.0f / std::sqrt(ref_ir[r] / 3072.0f + 1e-5f);
                }
                const uint32_t ssq_l1 = base;
                const uint32_t ir_l1 = base + 0x4000u;
                sess.write_l1(0u, root, ssq_l1, reinterpret_cast<const uint8_t *>(ss_in.data()), ss_in.size() * 4u);
                NcPfSpDesc dp2{};
                dp2.mode = 2u;
                dp2.src0_l1 = ssq_l1;
                dp2.out0_l1 = ir_l1;
                dp2.p[0] = nc_math::f2u(1.0f / 3072.0f);
                dp2.p[1] = nc_math::f2u(1e-5f);
                dp2.p[2] = kNBlk;
                sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dp2), sizeof(dp2));
                exec_unit_op(NC_PF_TRISC_SP_WR_BLK);
                std::vector<float> got_ir(64u);
                sess.read_l1(0u, root, ir_l1, reinterpret_cast<uint8_t *>(got_ir.data()), 256u);
                float max_ire = 0.0f;
                for (uint32_t r = 0u; r < 64u; ++r) {
                    max_ire = std::max(max_ire, std::fabs(got_ir[r] - ref_ir[r]) / std::max(1.0f, ref_ir[r]));
                }
                const bool okp2 = (max_ire < 5e-4f);
                unit_ok &= okp2;
                std::printf("  [SP_WR_BLK mode=2 SFPU rsqrt n=48] max_rel=%.4e %s\n", max_ire, okp2 ? "PASS" : "FAIL");
            }

            // Batched SP_WR_BLK (count=3, mode=0 and mode=1) + Batched SP_RS_WW (count=3)
            {
                constexpr uint32_t kCnt = 3u;
                const uint32_t r_ring = base + 0x00000u; // 2 slots x 0x6000
                const uint32_t h_ring = base + 0x0C000u; // 3 slots x 0x2000 (also tests stride 0x2000!)
                const uint32_t aux_ring = base + 0x12000u; // 2 slots x 0x1000
                // Fill 2 slots of r_ring with distinct data (b=0,2 read slot 0, b=1 reads slot 1)
                for (uint32_t sl = 0u; sl < 2u; ++sl) {
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        std::vector<uint16_t> tmp(kElems);
                        for (uint32_t i = 0u; i < kElems; ++i) {
                            tmp[i] = nc_math::f32_to_bf16(
                                std::sin(float((sl * 7u + s + 1u) * 19u + i * 5u)) * 0.9f);
                        }
                        sess.write_l1(0u, root, r_ring + sl * 0x6000u + s * 8192u,
                                      reinterpret_cast<const uint8_t *>(tmp.data()), 8192u);
                    }
                }
                NcPfSpDesc db1{};
                db1.mode = 0u;
                db1.count = kCnt;
                db1.r_l1[0] = r_ring;
                db1.r_l1[1] = r_ring + 0x2000u;
                db1.r_l1[2] = r_ring + 0x4000u;
                db1.out0_l1 = h_ring;
                db1.aux_l1 = aux_ring;
                db1.p[0] = nc_math::f2u(alpha[0]);
                db1.p[1] = nc_math::f2u(alpha[1]);
                db1.p[2] = nc_math::f2u(alpha[2]);
                db1.w_ready = kCnt;
                db1.o_free = kCnt + 4u;
                sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&db1), sizeof(db1));
                exec_unit_op(NC_PF_TRISC_SP_WR_BLK);
                std::vector<uint16_t> hb0(kElems), hb2(kElems);
                sess.read_l1(0u, root, h_ring + 0u * 0x2000u, reinterpret_cast<uint8_t *>(hb0.data()), 8192u);
                sess.read_l1(0u, root, h_ring + 2u * 0x2000u, reinterpret_cast<uint8_t *>(hb2.data()), 8192u);
                bool ok_bwr = (hb0 == hb2); // b=0 and b=2 used identical slot 0 input!
                // --- S5B_V2_PREFILL ---
                // Also verify Batched SP_WR_BLK mode=1 (count=4, distinct ir_ptrs + distinct nw_4r per block!)
                {
                    constexpr uint32_t kC4 = 4u;
                    const uint32_t h4_l1 = base + 0x00000u;     // 4 x 8 KiB = 32 KiB
                    const uint32_t nw4_l1 = base + 0x08000u;    // 4 x 1 KiB = 4 KiB
                    const uint32_t ir4_l1 = base + 0x09000u;    // 4 x 256 B = 1 KiB
                    const uint32_t irp_l1 = base + 0x09400u;    // 4 x 4 B
                    const uint32_t ao4_l1 = base + 0x0A000u;    // 4 x 8 KiB = 32 KiB
                    std::vector<std::vector<uint16_t>> h4(kC4, std::vector<uint16_t>(kElems));
                    std::vector<std::vector<float>> nw4(kC4, std::vector<float>(64u));
                    std::vector<std::vector<float>> ir4(kC4, std::vector<float>(64u));
                    uint32_t ir_ptrs_h[kC4];
                    for (uint32_t b = 0u; b < kC4; ++b) {
                        for (uint32_t i = 0u; i < kElems; ++i) {
                            h4[b][i] = nc_math::f32_to_bf16(std::sin(float((b + 1u) * 31u + i * 3u)) * 1.7f);
                        }
                        std::vector<float> nw_rep(256u);
                        for (uint32_t f = 0u; f < 4u; ++f) {
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                nw4[b][f * 16u + c] = 0.4f + 0.03f * float((b * 17u + f * 16u + c) % 41u);
                            }
                            for (uint32_t rep = 0u; rep < 4u; ++rep) {
                                std::memcpy(&nw_rep[(f * 4u + rep) * 16u], &nw4[b][f * 16u], 64u);
                            }
                        }
                        for (uint32_t r = 0u; r < 64u; ++r) {
                            ir4[b][r] = 0.25f + 0.015f * float((b * 19u + r) % 53u);
                        }
                        ir_ptrs_h[b] = ir4_l1 + b * 256u;
                        sess.write_l1(0u, root, h4_l1 + b * 8192u, reinterpret_cast<const uint8_t *>(h4[b].data()), 8192u);
                        sess.write_l1(0u, root, nw4_l1 + b * 1024u, reinterpret_cast<const uint8_t *>(nw_rep.data()), 1024u);
                        sess.write_l1(0u, root, ir4_l1 + b * 256u, reinterpret_cast<const uint8_t *>(ir4[b].data()), 256u);
                    }
                    sess.write_l1(0u, root, irp_l1, reinterpret_cast<const uint8_t *>(ir_ptrs_h), sizeof(ir_ptrs_h));
                    NcPfSpDesc dm1{};
                    dm1.mode = 1u;
                    dm1.count = kC4;
                    dm1.u_l1[0] = irp_l1;
                    dm1.src0_l1 = h4_l1;
                    dm1.src1_l1 = nw4_l1;
                    dm1.out0_l1 = ao4_l1;
                    dm1.o_free = kC4 + 4u;
                    sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dm1), sizeof(dm1));
                    exec_unit_op(NC_PF_TRISC_SP_WR_BLK);
                    float max_m1e[kC4]{};
                    for (uint32_t b = 0u; b < kC4; ++b) {
                        std::vector<uint16_t> got_b(kElems);
                        sess.read_l1(0u, root, ao4_l1 + b * 8192u, reinterpret_cast<uint8_t *>(got_b.data()), 8192u);
                        for (uint32_t f = 0u; f < 4u; ++f) {
                            for (uint32_t r = 0u; r < 64u; ++r) {
                                for (uint32_t col = 0u; col < 16u; ++col) {
                                    const uint32_t idx = (f * 64u + r) * 16u + col;
                                    const float hi = nc_math::bf16_to_f32(h4[b][idx]);
                                    const float ref = nc_math::bf16_to_f32(nc_math::f32_to_bf16((hi * ir4[b][r]) * nw4[b][f * 16u + col]));
                                    max_m1e[b] = std::max(max_m1e[b], std::fabs(nc_math::bf16_to_f32(got_b[idx]) - ref));
                                }
                            }
                        }
                    }
                    const bool ok_m1 = (max_m1e[0] == 0.0f && max_m1e[1] == 0.0f && max_m1e[2] == 0.0f && max_m1e[3] == 0.0f);
                    std::printf("  [SP_WR_BLK batched m1 cnt=4] max|da|=(%.4e, %.4e, %.4e, %.4e) %s\n",
                                max_m1e[0], max_m1e[1], max_m1e[2], max_m1e[3], ok_m1 ? "BIT-EXACT" : "DIFF");
                    ok_bwr &= (max_m1e[0] <= 2e-2f && max_m1e[1] <= 2e-2f && max_m1e[2] <= 2e-2f && max_m1e[3] <= 2e-2f);
                }
                // Wave B2: Verify NC_PF_TRISC_MOE_GEMM_MT (4-strip x 64-row 64x64 multi-tile grouped-MoE GEMM!)
                // Tests BFP4 + BFP8, m_rows={8,24,64,80,128} (m_blks=1 & 2, partial & full m_rg), act_mode={0,1,4},
                // plus direct cycle comparison vs old NC_PF_TRISC_MOE_GEMM at exact w1 (K=768, 8 strips) shape!
                {
                    constexpr uint32_t K = 768u;
                    constexpr uint32_t k_tiles = K / 16u;
                    constexpr uint32_t n_strips = 8u; // 2 N-blocks x 4 strips -> exercises BOTH 8-slot ring & double-buffering!
                    constexpr uint32_t kMtWRingStride = 0x4800u;
                    constexpr uint32_t kMtX = NC_PF_X_ACT_ADDR;          // 0x050000 (192 KiB)
                    constexpr uint32_t kMtOut = kMtX + 0x30000u;         // 0x080000 (64 KiB)
                    constexpr uint32_t kMtWRing = kMtOut + 0x20000u;     // 0x0A0000 (8 x 18 KiB = 144 KiB)
                    constexpr uint32_t kMtScales = kMtWRing + 0x24000u;  // 0x0C4000
                    for (const uint32_t wfmt : {NC_WFMT_BFP4, NC_WFMT_BFP8}) {
                        if (use_sim) {
                            break; // ttsim lacks cfg[70]=0x051 pack conv & >32-deep pipe-1 inst FIFO
                        }
                        const uint32_t tile_b = (wfmt == NC_WFMT_BFP4) ? 144u : 272u;
                        const uint32_t strip_b = k_tiles * tile_b;
                        std::vector<float> w_deq(n_strips * 16u * K, 0.0f);
                        for (uint32_t s = 0u; s < n_strips; ++s) {
                            std::vector<float> w_rows(16u * K);
                            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                for (uint32_t k = 0u; k < K; ++k) {
                                    if (s == 0u && k < 64u) {
                                        w_rows[oc * K + k] = (oc < 8u) ? (0.125f * float(oc + 1u)) : (-0.125f * float(oc - 7u));
                                    } else {
                                        w_rows[oc * K + k] = std::sin(float((s * 16u + oc + 1u) * 19u + k * 7u)) * 0.25f;
                                    }
                                }
                            }
                            std::vector<uint8_t> w_strip(strip_b);
                            if (wfmt == NC_WFMT_BFP4) {
                                nc::pack_bfp4_strip_chunked(w_rows.data(), K, w_strip.data());
                                const uint8_t *e_ptr = w_strip.data();
                                const uint8_t *d_ptr = e_ptr + k_tiles * 16u;
                                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                                    for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                        const uint8_t e = e_ptr[kt * 16u + oc];
                                        const uint8_t *row_d = d_ptr + (kt * 16u + oc) * 8u;
                                        for (uint32_t k0 = 0u; k0 < 16u; ++k0) {
                                            const uint8_t b = row_d[k0 >> 1];
                                            const uint8_t nib = (k0 & 1u) ? (b >> 4) : (b & 0xFu);
                                            float v = 0.0f;
                                            if (e != 0u && (nib & 7u) != 0u) {
                                                const float sgn = (nib & 8u) ? -1.0f : 1.0f;
                                                v = sgn * std::ldexp(float(nib & 7u), int(e) - 127 - 2);
                                            }
                                            w_deq[(s * 16u + oc) * K + kt * 16u + k0] = v;
                                        }
                                    }
                                }
                            } else {
                                nc::pack_bfp8_strip_chunked(w_rows.data(), K, w_strip.data());
                                for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                    nc::unpack_bfp8_strip_row(w_strip.data(), K, oc, w_deq.data() + (s * 16u + oc) * K);
                                }
                            }
                            sess.write_l1(0u, root, kMtWRing + s * kMtWRingStride, w_strip.data(), strip_b);
                        }
                        for (const uint32_t mr : {8u, 24u, 64u, 80u, 128u}) {
                            const uint32_t rg = (mr + 7u) >> 3;
                            const uint32_t m_blks = (rg > 8u) ? 2u : 1u;
                            std::vector<uint16_t> x_rm(mr * K);
                            std::vector<float> scales(m_blks * 64u, 0.0f);
                            for (uint32_t m = 0u; m < mr; ++m) {
                                scales[m] = (m & 1u ? -1.0f : 1.0f) * (0.15f + 0.008f * float(m));
                                const float amp = 0.4f;
                                for (uint32_t k = 0u; k < K; ++k) {
                                    if ((m == 0u || m == 2u) && k < 64u) {
                                        x_rm[m * K + k] = nc_math::f32_to_bf16(4.0f);
                                    } else if ((m == 1u || m == 3u) && k < 64u) {
                                        x_rm[m * K + k] = nc_math::f32_to_bf16(-4.0f);
                                    } else {
                                        x_rm[m * K + k] = nc_math::f32_to_bf16(std::cos(float((m + 1u) * 13u + k * 5u)) * amp);
                                    }
                                }
                            }
                            // Face-contiguous [mb][k][64 x 16 BF16]
                            std::vector<uint16_t> x_mt(m_blks * k_tiles * 64u * 16u, 0u);
                            for (uint32_t m = 0u; m < mr; ++m) {
                                const uint32_t mb = m >> 6;
                                const uint32_t r = m & 63u;
                                for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                                    std::memcpy(&x_mt[((mb * k_tiles + kt) * 64u + r) * 16u],
                                                &x_rm[m * K + kt * 16u], 32u);
                                }
                            }
                            sess.write_l1(0u, root, kMtX, reinterpret_cast<const uint8_t *>(x_mt.data()), x_mt.size() * 2u);
                            sess.write_l1(0u, root, kMtScales, reinterpret_cast<const uint8_t *>(scales.data()), scales.size() * 4u);

                            std::vector<float> dot_ref(n_strips * mr * 16u, 0.0f);
                            for (uint32_t s = 0u; s < n_strips; ++s) {
                                for (uint32_t m = 0u; m < mr; ++m) {
                                    for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                        double acc = 0.0;
                                        for (uint32_t k = 0u; k < K; ++k) {
                                            acc += double(nc_math::bf16_to_f32(x_rm[m * K + k])) *
                                                   double(w_deq[(s * 16u + oc) * K + k]);
                                        }
                                        dot_ref[(s * mr + m) * 16u + oc] = float(acc);
                                    }
                                }
                            }

                            std::vector<float> got_am0;
                            for (const uint32_t am : {0u, 1u, 2u, 3u, 4u}) {
                                NcPfMoeGemmDesc d{};
                                d.num_strips = n_strips;
                                d.k_tiles = k_tiles;
                                d.wfmt = wfmt;
                                d.m_rows = mr;
                                d.rg = rg;
                                d.act_mode = am;
                                d.x_l1_base = kMtX;
                                d.out_l1_base = kMtOut;
                                d.out_s_stride = n_strips;
                                d.scales_l1 = kMtScales;
                                d.w_ring_base = kMtWRing;
                                d.w_ring_stride = kMtWRingStride;
                                d.w_ready = n_strips;
                                sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&d), sizeof(d));
                                exec_unit_op(NC_PF_TRISC_MOE_GEMM_MT);
                                NcPfMoeGemmDesc d_back{};
                                sess.read_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<uint8_t *>(&d_back), sizeof(d_back));
                                const uint32_t cyc = d_back.w_free;

                                float max_e = 0.0f;
                                if (am == 0u || am == 2u) {
                                    std::vector<float> got(m_blks * n_strips * 64u * 16u);
                                    sess.read_l1(0u, root, kMtOut, reinterpret_cast<uint8_t *>(got.data()), got.size() * 4u);
                                    if (am == 0u) {
                                        got_am0 = got;
                                    }
                                    for (uint32_t m = 0u; m < mr; ++m) {
                                        const uint32_t mb = m >> 6;
                                        const uint32_t r = m & 63u;
                                        for (uint32_t s = 0u; s < n_strips; ++s) {
                                            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                                const float raw = dot_ref[(s * mr + m) * 16u + oc];
                                                const float ref = (am == 2u) ? (raw * scales[m]) : raw;
                                                const float gv = got[((mb * n_strips + s) * 64u + r) * 16u + oc];
                                                max_e = std::max(max_e, std::fabs(gv - ref));
                                            }
                                        }
                                    }
                                } else {
                                    std::vector<uint16_t> got(m_blks * n_strips * 64u * 16u);
                                    sess.read_l1(0u, root, kMtOut, reinterpret_cast<uint8_t *>(got.data()), got.size() * 2u);
                                    for (uint32_t m = 0u; m < mr; ++m) {
                                        const uint32_t mb = m >> 6;
                                        const uint32_t r = m & 63u;
                                        for (uint32_t s = 0u; s < n_strips; ++s) {
                                            for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                                const float raw = dot_ref[(s * mr + m) * 16u + oc];
                                                const uint32_t out_idx = ((mb * n_strips + s) * 64u + r) * 16u + oc;
                                                const float rv = (am == 1u) ? nc_math::clamped_relu2(got_am0[out_idx])
                                                                            : ((am == 4u) ? (raw * scales[m]) : raw);
                                                const float ref_b = nc_math::bf16_to_f32(nc_math::f32_to_bf16(rv));
                                                const float gv = nc_math::bf16_to_f32(got[out_idx]);
                                                max_e = std::max(max_e, std::fabs(gv - ref_b));
                                            }
                                        }
                                    }
                                }
                                const float tol = (am == 1u) ? 0.25f : 0.15f;
                                const bool okm = (max_e < tol);
                                ok_bwr &= okm;
                                std::printf("  [MOE_GEMM_MT fmt=%u m=%u am=%u] max|d|=%.4e cyc=%u %s\n",
                                            wfmt, mr, am, max_e, cyc, okm ? "PASS" : "FAIL");
                            }
                        }
                    }

                    // Verify NC_PF_TRISC_SP_WW_WR (73u) bit-for-bit vs SP_RS_WW + SP_WR_BLK(mode=0)
                    {
                        const uint32_t kU = base + 0x00000u;
                        const uint32_t kR = base + 0x10000u;
                        const uint32_t kU5 = base + 0x22000u;
                        const uint32_t kH = base + 0x26000u;
                        const uint32_t kAux = base + 0x2C000u;
                        const float rf[3] = {0.9375f, 0.96875f, 0.953125f};
                        const float wf[3] = {1.125f, 0.625f, 1.375f};
                        const float af[3] = {0.75f, 0.375f, 0.5f};

                        for (uint32_t wmode = 0u; wmode < 4u; ++wmode) {
                            for (uint32_t cnt = 1u; cnt <= 3u; cnt += 2u) {
                                std::vector<uint16_t> u_in(2u * 4u * kElems);
                                std::vector<uint16_t> u5_in(2u * kElems);
                                std::vector<uint16_t> r_ww_in(cnt * 3u * kElems);
                                for (uint32_t b = 0u; b < 2u; ++b) {
                                    for (uint32_t w = 0u; w < 4u; ++w) {
                                        for (uint32_t i = 0u; i < kElems; ++i) {
                                            const float v = std::sin(0.013f * float(i + 1u) + float(w * 7u + b * 3u + wmode));
                                            u_in[(b * 4u + w) * kElems + i] = nc_math::f32_to_bf16(v * 0.5f);
                                        }
                                    }
                                    for (uint32_t i = 0u; i < kElems; ++i) {
                                        const float v = std::cos(0.017f * float(i + 1u) + float(b * 5u + wmode));
                                        u5_in[b * kElems + i] = nc_math::f32_to_bf16(v * 0.4f);
                                    }
                                }
                                for (uint32_t b = 0u; b < cnt; ++b) {
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        for (uint32_t i = 0u; i < kElems; ++i) {
                                            const float v = std::sin(0.019f * float(i + 1u) + float(s * 11u + b * 17u));
                                            r_ww_in[(b * 3u + s) * kElems + i] = nc_math::f32_to_bf16(v * 1.25f);
                                        }
                                    }
                                }

                                std::vector<uint16_t> ref_r(cnt * 3u * kElems);
                                std::vector<uint16_t> ref_h_ww(cnt * kElems);
                                std::vector<uint32_t> ref_ssq(cnt * 64u);
                                for (uint32_t b = 0u; b < cnt; ++b) {
                                    const uint32_t ub = (cnt > 1u) ? (b & 1u) : 0u;
                                    for (uint32_t w = 0u; w < 4u; ++w) {
                                        sess.write_l1(0u, root, kU + w * 8192u,
                                                      reinterpret_cast<const uint8_t *>(&u_in[(ub * 4u + w) * kElems]),
                                                      8192u);
                                    }
                                    sess.write_l1(0u, root, kU5,
                                                  reinterpret_cast<const uint8_t *>(&u5_in[ub * kElems]), 8192u);
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        sess.write_l1(0u, root, kR + s * 8192u,
                                                      reinterpret_cast<const uint8_t *>(&r_ww_in[(b * 3u + s) * kElems]),
                                                      8192u);
                                    }
                                    NcPfSpDesc dww{};
                                    dww.mode = wmode;
                                    dww.count = 1u;
                                    dww.src0_l1 = kU5;
                                    for (uint32_t w = 0u; w < 4u; ++w) {
                                        dww.u_l1[w] = kU + w * 8192u;
                                    }
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        dww.r_l1[s] = kR + s * 8192u;
                                        dww.p[s * 2u + 0u] = nc_math::f2u(rf[s]);
                                        dww.p[s * 2u + 1u] = nc_math::f2u(wf[s]);
                                    }
                                    sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dww),
                                                  sizeof(dww));
                                    exec_unit_op(NC_PF_TRISC_SP_RS_WW);
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        sess.read_l1(0u, root, kR + s * 8192u,
                                                     reinterpret_cast<uint8_t *>(&ref_r[(b * 3u + s) * kElems]), 8192u);
                                    }

                                    NcPfSpDesc dwr{};
                                    dwr.mode = 0u;
                                    dwr.count = 1u;
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        dwr.r_l1[s] = kR + s * 8192u;
                                        dwr.p[s] = nc_math::f2u(af[s]);
                                    }
                                    dwr.out0_l1 = kH;
                                    dwr.aux_l1 = kAux;
                                    sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dwr),
                                                  sizeof(dwr));
                                    exec_unit_op(NC_PF_TRISC_SP_WR_BLK);
                                    sess.read_l1(0u, root, kH, reinterpret_cast<uint8_t *>(&ref_h_ww[b * kElems]), 8192u);
                                    std::vector<uint32_t> aux_tmp(1024u);
                                    sess.read_l1(0u, root, kAux, reinterpret_cast<uint8_t *>(aux_tmp.data()), 4096u);
                                    for (uint32_t r = 0u; r < 64u; ++r) {
                                        ref_ssq[b * 64u + r] = aux_tmp[r * 16u];
                                    }
                                }

                                for (uint32_t b = 0u; b < ((cnt > 1u) ? 2u : 1u); ++b) {
                                    for (uint32_t w = 0u; w < 4u; ++w) {
                                        sess.write_l1(0u, root, kU + b * 0x8000u + w * 8192u,
                                                      reinterpret_cast<const uint8_t *>(&u_in[(b * 4u + w) * kElems]),
                                                      8192u);
                                    }
                                    sess.write_l1(0u, root, kU5 + b * 0x2000u,
                                                  reinterpret_cast<const uint8_t *>(&u5_in[b * kElems]), 8192u);
                                }
                                for (uint32_t b = 0u; b < cnt; ++b) {
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        sess.write_l1(0u, root, kR + b * 0x6000u + s * 8192u,
                                                      reinterpret_cast<const uint8_t *>(&r_ww_in[(b * 3u + s) * kElems]),
                                                      8192u);
                                    }
                                }
                                NcPfSpDesc df{};
                                df.mode = wmode;
                                df.count = cnt;
                                df.src0_l1 = kU5;
                                df.out0_l1 = kH;
                                df.aux_l1 = kAux;
                                for (uint32_t w = 0u; w < 4u; ++w) {
                                    df.u_l1[w] = kU + w * 8192u;
                                }
                                for (uint32_t s = 0u; s < 3u; ++s) {
                                    df.r_l1[s] = kR + s * 8192u;
                                    df.p[s * 2u + 0u] = nc_math::f2u(rf[s]);
                                    df.p[s * 2u + 1u] = nc_math::f2u(wf[s]);
                                    df.a[s] = nc_math::f2u(af[s]);
                                }
                                df.w_ready = cnt;
                                df.w_free = 0u;
                                df.o_ready = 0u;
                                df.o_free = cnt + 2u;
                                sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&df),
                                              sizeof(df));
                                exec_unit_op(NC_PF_TRISC_SP_WW_WR);

                                uint32_t r_diff = 0u, h_diff = 0u, s_diff = 0u;
                                for (uint32_t b = 0u; b < cnt; ++b) {
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        std::vector<uint16_t> got_r(kElems);
                                        sess.read_l1(0u, root, kR + b * 0x6000u + s * 8192u,
                                                     reinterpret_cast<uint8_t *>(got_r.data()), 8192u);
                                        for (uint32_t i = 0u; i < kElems; ++i) {
                                            if (got_r[i] != ref_r[(b * 3u + s) * kElems + i]) {
                                                ++r_diff;
                                            }
                                        }
                                    }
                                    std::vector<uint16_t> got_h_ww(kElems);
                                    sess.read_l1(0u, root, kH + b * 8192u, reinterpret_cast<uint8_t *>(got_h_ww.data()),
                                                 8192u);
                                    for (uint32_t i = 0u; i < kElems; ++i) {
                                        if (got_h_ww[i] != ref_h_ww[b * kElems + i]) {
                                            ++h_diff;
                                        }
                                    }
                                }
                                for (uint32_t b = (cnt > 2u ? cnt - 2u : 0u); b < cnt; ++b) {
                                    std::vector<uint32_t> aux_got(1024u);
                                    sess.read_l1(0u, root, kAux + (cnt > 1u ? ((b & 1u) * 4096u) : 0u),
                                                 reinterpret_cast<uint8_t *>(aux_got.data()), 4096u);
                                    for (uint32_t r = 0u; r < 64u; ++r) {
                                        if (aux_got[r * 16u] != ref_ssq[b * 64u + r]) {
                                            ++s_diff;
                                        }
                                    }
                                }
                                const bool okf = (r_diff == 0u && h_diff == 0u && s_diff == 0u);
                                ok_bwr &= okf;
                                std::printf("  [SP_WW_WR mode=%u cnt=%u] bit_diff(R=%u H=%u SSQ=%u) %s\n", wmode, cnt,
                                            r_diff, h_diff, s_diff, okf ? "PASS" : "FAIL");
                            }
                        }
                    }

                    // Verify NCRISC DSA_PACK_S5 (11u), DSA_RADIX_M1 (10u), and DSA_HIST (hmax4 + 12b bmax11)!
                    {
                        auto exec_ncrisc = [&](uint32_t nc_op, const NcPfNcriscMb &nmb) {
                            sess.write_l1(0u, root, NC_PF_NCRISC_MB_ADDR + 12u,
                                          reinterpret_cast<const uint8_t *>(&nmb) + 12u, sizeof(nmb) - 12u);
                            NcPfSpDesc dnc{};
                            dnc.p[0] = nc_op;
                            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dnc), sizeof(dnc));
                            exec_unit_op(46u);
                        };

                        // 1. DSA_PACK_S5 (11u): 50/50 split vs SW RNE bit-exact
                        {
                            std::vector<uint16_t> tail(10240u, 0u);
                            for (uint32_t i = 0u; i < 10240u; ++i) {
                                const float v = (i % 73u == 0u) ? 0.0f : std::sin(float(i * 19u + 7u)) * 3.5f;
                                tail[i] = nc_math::f32_to_bf16(v);
                            }
                            std::vector<uint8_t> ref_blk(NC_DSA_BLK_BYTES, 0u);
                            nc_dsa_util::pack_bfp8_16tok_kv_idx_int(tail.data(), tail.data() + 4096u,
                                                                    tail.data() + 8192u, ref_blk.data());
                            constexpr uint32_t kTailL1 = NC_PF_X_ACT_ADDR;
                            constexpr uint32_t kOutL1 = NC_PF_X_ACT_ADDR + 0x06000u;
                            std::vector<uint8_t> zeros(NC_DSA_BLK_BYTES, 0xA5u);
                            sess.write_l1(0u, root, kTailL1, reinterpret_cast<const uint8_t *>(tail.data()),
                                          tail.size() * 2u);
                            sess.write_l1(0u, root, kOutL1, zeros.data(), zeros.size());
                            NcPfNcriscMb nmb{};
                            nmb.src_l1 = kTailL1;
                            nmb.dst_l1 = kOutL1;
                            nmb.bs = 0u;
                            nmb.rg = 20u;
                            exec_ncrisc(NC_PF_NC_OP_DSA_PACK_S5, nmb);
                            nmb.bs = 20u;
                            nmb.rg = 40u;
                            exec_ncrisc(NC_PF_NC_OP_DSA_PACK_S5, nmb);
                            std::vector<uint8_t> got_blk(NC_DSA_BLK_BYTES, 0u);
                            sess.read_l1(0u, root, kOutL1, got_blk.data(), got_blk.size());
                            uint32_t b_diff = 0u;
                            for (uint32_t i = 0u; i < NC_DSA_BLK_BYTES; ++i) {
                                if (got_blk[i] != ref_blk[i]) {
                                    ++b_diff;
                                }
                            }
                            const bool s5_ok = (b_diff == 0u);
                            ok_bwr &= s5_ok;
                            std::printf("  [NCRISC DSA_PACK_S5(11)] %s | byte_diff=%u/%u\n", s5_ok ? "PASS" : "FAIL",
                                        b_diff, NC_DSA_BLK_BYTES);
                        }

                        // 2. DSA_RADIX_M1 (10u, 1-cycle LDM hist[1024]) exact Top-2048
                        {
                            constexpr uint32_t n_tok = 4u;
                            constexpr uint32_t n_blks = 256u;
                            constexpr uint32_t pos0 = 4092u;
                            constexpr uint32_t blk_stride_f = 64u;
                            std::vector<float> scores(n_blks * blk_stride_f, 0.0f);
                            for (uint32_t b = 0u; b < n_blks; ++b) {
                                for (uint32_t q = 0u; q < n_tok; ++q) {
                                    for (uint32_t k = 0u; k < 16u; ++k) {
                                        const uint32_t pos = (b << 4) + k;
                                        float v = std::sin(float((q + 1u) * 37u + pos * 13u)) * 10.0f;
                                        if ((pos & 31u) == 7u) {
                                            v = 0.125f;
                                        } else if ((pos & 63u) == 19u) {
                                            v = -0.0f;
                                        }
                                        scores[b * blk_stride_f + q * 16u + k] = v;
                                    }
                                }
                            }
                            constexpr uint32_t kScL1 = NC_PF_X_ACT_ADDR;
                            constexpr uint32_t kMkL1 = NC_PF_SCRATCH_ADDR;
                            constexpr uint32_t kTmpL1 = NC_PF_SCRATCH_ADDR + 0x4000u;
                            sess.write_l1(0u, root, kScL1, reinterpret_cast<const uint8_t *>(scores.data()),
                                          scores.size() * 4u);
                            std::vector<uint16_t> mk_zero(n_tok * n_blks, 0u);
                            sess.write_l1(0u, root, kMkL1, reinterpret_cast<const uint8_t *>(mk_zero.data()),
                                          mk_zero.size() * 2u);
                            NcPfNcriscMb nmb{};
                            nmb.src_l1 = kScL1;
                            nmb.dst_l1 = kMkL1;
                            nmb.items_l1 = kTmpL1;
                            nmb.bs = 0u;
                            nmb.rg = n_tok;
                            nmb.dram_noc1[0] = blk_stride_f;
                            nmb.dram_noc1[1] = n_blks;
                            nmb.dram_noc1[2] = pos0;
                            exec_ncrisc(NC_PF_NC_OP_DSA_RADIX_M1, nmb);
                            std::vector<uint16_t> got_mk(n_tok * n_blks, 0u);
                            sess.read_l1(0u, root, kMkL1, reinterpret_cast<uint8_t *>(got_mk.data()),
                                         got_mk.size() * 2u);
                            uint32_t mk_bad = 0u;
                            for (uint32_t q = 0u; q < n_tok; ++q) {
                                const uint32_t nav = pos0 + q + 1u;
                                std::vector<std::pair<uint32_t, uint32_t>> items(nav);
                                for (uint32_t p = 0u; p < nav; ++p) {
                                    uint32_t u = 0u;
                                    std::memcpy(&u, &scores[(p >> 4) * blk_stride_f + q * 16u + (p & 15u)], 4u);
                                    const uint32_t o = u ^ (uint32_t(int32_t(u) >> 31) | 0x80000000u);
                                    items[p] = {o, p};
                                }
                                std::sort(items.begin(), items.end(), [](const auto &a, const auto &b) {
                                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                                });
                                std::vector<uint16_t> ref_mk(n_blks, 0u);
                                for (uint32_t i = 0u; i < NC_DSA_TOPK; ++i) {
                                    ref_mk[items[i].second >> 4] |= uint16_t(1u << (items[i].second & 15u));
                                }
                                for (uint32_t b = 0u; b < n_blks; ++b) {
                                    if (got_mk[q * n_blks + b] != ref_mk[b]) {
                                        ++mk_bad;
                                    }
                                }
                            }
                            const bool rad_ok = (mk_bad == 0u);
                            ok_bwr &= rad_ok;
                            std::printf("  [NCRISC DSA_RADIX_M1(10)] %s | mask16_bad=%u/%u\n", rad_ok ? "PASS" : "FAIL",
                                        mk_bad, n_tok * n_blks);
                        }

                        // 3. DSA_HIST (hmax4 + 12-bit packed bmax11 + branchless unpack)
                        {
                            constexpr uint32_t n_tok = 3u;
                            constexpr uint32_t max_blks = 45u;
                            constexpr uint32_t n_u32_stride = ((max_blks + 7u) >> 3) * 3u;
                            constexpr uint32_t blk_stride_f = 64u;
                            std::vector<uint32_t> sc_u32(max_blks * blk_stride_f, 0u);
                            for (uint32_t b = 0u; b < max_blks; ++b) {
                                for (uint32_t q = 0u; q < n_tok; ++q) {
                                    for (uint32_t k = 0u; k < 16u; ++k) {
                                        const float v = std::cos(float((q + 1u) * 41u + (b * 16u + k) * 7u)) * 12.0f;
                                        uint32_t u = 0u;
                                        std::memcpy(&u, &v, 4u);
                                        sc_u32[b * blk_stride_f + q * 16u + k] = u;
                                    }
                                }
                            }
                            constexpr uint32_t kScL1 = NC_PF_X_ACT_ADDR;
                            constexpr uint32_t kHistL1 = NC_PF_SCRATCH_ADDR;
                            constexpr uint32_t kBmaxL1 = NC_PF_SCRATCH_ADDR + 0x04000u;
                            std::vector<uint16_t> hzero(n_tok * 2048u, 0u);
                            std::vector<uint32_t> bzero(n_tok * n_u32_stride, 0u);
                            sess.write_l1(0u, root, kScL1, reinterpret_cast<const uint8_t *>(sc_u32.data()),
                                          sc_u32.size() * 4u);
                            sess.write_l1(0u, root, kHistL1, reinterpret_cast<const uint8_t *>(hzero.data()),
                                          hzero.size() * 2u);
                            sess.write_l1(0u, root, kBmaxL1, reinterpret_cast<const uint8_t *>(bzero.data()),
                                          bzero.size() * 4u);
                            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                                const uint32_t b0 = (pass == 0u) ? 0u : 32u;
                                const uint32_t cnt = (pass == 0u) ? 32u : 13u;
                                NcPfNcriscMb nmb{};
                                nmb.src_l1 = kScL1 + b0 * blk_stride_f * 4u;
                                nmb.dst_l1 = kHistL1;
                                nmb.items_l1 = kBmaxL1;
                                nmb.bs = 0u;
                                nmb.rg = n_tok;
                                nmb.exp_out_dram = b0;
                                nmb.vc = cnt;
                                nmb._pad0 = 8u;
                                nmb.dram_noc1[0] = blk_stride_f;
                                nmb.dram_noc1[1] = n_u32_stride;
                                nmb.dram_noc1[2] = 0u;
                                nmb.dram_noc1[3] = max_blks;
                                exec_ncrisc(NC_PF_NC_OP_DSA_HIST, nmb);
                            }
                            std::vector<uint16_t> got_hist(n_tok * 2048u, 0u);
                            std::vector<uint32_t> got_bm(n_tok * n_u32_stride, 0u);
                            sess.read_l1(0u, root, kHistL1, reinterpret_cast<uint8_t *>(got_hist.data()),
                                         got_hist.size() * 2u);
                            sess.read_l1(0u, root, kBmaxL1, reinterpret_cast<uint8_t *>(got_bm.data()),
                                         got_bm.size() * 4u);
                            auto unpack_8_ge = [](const uint32_t *p, uint32_t cl) -> uint32_t {
                                const uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
                                const uint32_t v0 = w0 & 0xFFFu;
                                const uint32_t v1 = (w0 >> 12) & 0xFFFu;
                                const uint32_t v2 = (w0 >> 24) | ((w1 & 0xFu) << 8);
                                const uint32_t v3 = (w1 >> 4) & 0xFFFu;
                                const uint32_t v4 = (w1 >> 16) & 0xFFFu;
                                const uint32_t v5 = (w1 >> 28) | ((w2 & 0xFFu) << 4);
                                const uint32_t v6 = (w2 >> 8) & 0xFFFu;
                                const uint32_t v7 = w2 >> 20;
                                return (uint32_t(v0 >= cl) << 0u) | (uint32_t(v1 >= cl) << 1u) |
                                       (uint32_t(v2 >= cl) << 2u) | (uint32_t(v3 >= cl) << 3u) |
                                       (uint32_t(v4 >= cl) << 4u) | (uint32_t(v5 >= cl) << 5u) |
                                       (uint32_t(v6 >= cl) << 6u) | (uint32_t(v7 >= cl) << 7u);
                            };
                            uint32_t h_bad = 0u, bs_bad = 0u;
                            const uint32_t test_cls[n_tok] = {1550u, 1620u, 0u};
                            for (uint32_t q = 0u; q < n_tok; ++q) {
                                std::vector<uint16_t> ref_hist(2048u, 0u);
                                std::vector<uint32_t> ref_mx(max_blks, 0u);
                                for (uint32_t b = 0u; b < max_blks; ++b) {
                                    const uint32_t *sp = sc_u32.data() + b * blk_stride_f + q * 16u;
                                    const uint32_t b0v = pf_dsa_bin11_u32(sp[0]), b1v = pf_dsa_bin11_u32(sp[1]);
                                    const uint32_t b2v = pf_dsa_bin11_u32(sp[8]), b3v = pf_dsa_bin11_u32(sp[9]);
                                    ++ref_hist[b0v];
                                    ++ref_hist[b1v];
                                    ++ref_hist[b2v];
                                    ++ref_hist[b3v];
                                    ref_mx[b] = std::max(std::max(b0v, b1v), std::max(b2v, b3v));
                                }
                                for (uint32_t i = 0u; i < 2048u; ++i) {
                                    if (got_hist[q * 2048u + i] != ref_hist[i]) {
                                        ++h_bad;
                                    }
                                }
                                const uint32_t cl = test_cls[q];
                                const uint32_t *bmq = got_bm.data() + q * n_u32_stride;
                                const uint32_t w0_got = unpack_8_ge(bmq + 0u, cl) | (unpack_8_ge(bmq + 3u, cl) << 8) |
                                                        (unpack_8_ge(bmq + 6u, cl) << 16) |
                                                        (unpack_8_ge(bmq + 9u, cl) << 24);
                                const uint32_t rem = max_blks & 31u;
                                const uint32_t w1_got = (unpack_8_ge(bmq + 12u, cl) | (unpack_8_ge(bmq + 15u, cl) << 8)) &
                                                        ((1u << rem) - 1u);
                                uint32_t w0_ref = 0u, w1_ref = 0u;
                                for (uint32_t b = 0u; b < 32u; ++b) {
                                    if (ref_mx[b] >= cl) {
                                        w0_ref |= (1u << b);
                                    }
                                }
                                for (uint32_t b = 32u; b < max_blks; ++b) {
                                    if (ref_mx[b] >= cl) {
                                        w1_ref |= (1u << (b - 32u));
                                    }
                                }
                                if (w0_got != w0_ref || w1_got != w1_ref) {
                                    ++bs_bad;
                                }
                            }
                            const bool hist_ok = (h_bad == 0u && bs_bad == 0u);
                            ok_bwr &= hist_ok;
                            std::printf("  [NCRISC DSA_HIST hmax4+12b] %s | h_bad=%u bs_bad=%u\n",
                                        hist_ok ? "PASS" : "FAIL", h_bad, bs_bad);
                        }

                        // 4. Track B Leap 1 + Wave 2 Leap B2: Head-Major 2-REPLAY DSA_IDX_BMM_64 (75u) vs 52u
                        {
                            constexpr uint32_t kKidxL1 = NC_PF_X_ACT_ADDR;            // 0x050000: 32 x 2,176 B
                            constexpr uint32_t kQ52L1 = NC_PF_W_RING_ADDR + 0x12000u; // 0x0C2000: <= 16 KiB
                            constexpr uint32_t kQ75L1 = NC_PF_W_RING_ADDR + 0x17000u; // 0x0C7000: <= 18 KiB (n_grp<=9)
                            constexpr uint32_t kWL1 = NC_PF_W_RING_ADDR + 0x1C000u;   // 0x0CC000: <=  4 KiB (52u)
                            constexpr uint32_t kW75L1 = NC_PF_W_RING_ADDR + 0x1E000u; // 0x0CE000: <= 2.5 KiB (75u)
                            constexpr uint32_t kOut52L1 = NC_PF_SCRATCH_ADDR;         // 0x0F4000: 48 KiB
                            constexpr uint32_t kOut75L1 = NC_PF_SCRATCH_ADDR + 0xC000u; // 0x100000: 48 KiB
                            uint32_t rng = 0x517CC1B7u;
                            auto rnd_idx = [&]() -> float {
                                rng = rng * 1664525u + 1013904223u;
                                return (float(int32_t(rng)) / 2147483648.0f) * 2.0f;
                            };
                            constexpr uint32_t kMaxBlks = 32u;
                            std::vector<uint8_t> kidx_bfp8(kMaxBlks * 2176u, 0u);
                            std::vector<uint16_t> kv_zero(16u * 256u, 0u), ki_tmp(16u * 128u, 0u);
                            std::vector<uint8_t> blk_tmp(NC_DSA_BLK_BYTES, 0u);
                            for (uint32_t b = 0u; b < kMaxBlks; ++b) {
                                for (auto &v : ki_tmp) {
                                    v = nc_math::f32_to_bf16(rnd_idx());
                                }
                                nc_dsa_util::pack_bfp8_16tok_kv_idx_int(kv_zero.data(), kv_zero.data(), ki_tmp.data(),
                                                                        blk_tmp.data());
                                std::memcpy(kidx_bfp8.data() + b * 2176u, blk_tmp.data() + 8704u, 2176u);
                            }
                            sess.write_l1(0u, root, kKidxL1, kidx_bfp8.data(), kidx_bfp8.size());

                            auto run_idx_cmp = [&](const char *tag, uint32_t num_blks, uint32_t n_tok,
                                                   uint32_t mode) -> bool {
                                const uint32_t n_grp = (n_tok + 1u) >> 1;
                                const uint32_t n_full_q = n_grp >> 1;
                                const uint32_t has_tail = n_grp & 1u;
                                const uint32_t n_packs = (n_grp + 1u) >> 1;
                                const uint32_t out_stride = n_packs * 256u;
                                const uint32_t n_rows = n_tok * 4u;
                                std::vector<uint16_t> q_rm(n_rows * 128u);
                                for (auto &v : q_rm) {
                                    v = nc_math::f32_to_bf16(rnd_idx());
                                }
                                // Mix positive & negative weights to stress SFPABS ReLU + -0.0f canonicalization!
                                std::vector<float> w_raw(n_tok * 4u, 0.0f);
                                for (uint32_t q = 0u; q < n_tok; ++q) {
                                    for (uint32_t h = 0u; h < 4u; ++h) {
                                        const float sgn = (((q + h) & 3u) == 0u) ? -1.0f : 1.0f;
                                        w_raw[q * 4u + h] = sgn * (0.25f + 0.15f * float(h) + 0.05f * float(q & 3u));
                                    }
                                }
                                // Run 52u reference (in 2 chunks if n_tok > 16 since 52u caps at 16 tok / 8 grp)
                                std::vector<float> ref_f(num_blks * n_packs * 64u, 0.0f);
                                uint32_t cyc52 = 0u;
                                for (uint32_t q0 = 0u; q0 < n_tok; q0 += 16u) {
                                    const uint32_t s_nt = std::min<uint32_t>(16u, n_tok - q0);
                                    const uint32_t s_ng = (s_nt + 1u) >> 1;
                                    const uint32_t s_npk = (s_ng + 1u) >> 1;
                                    std::vector<float> wb(s_ng * 8u * 16u, 0.0f);
                                    for (uint32_t sq = 0u; sq < s_nt; ++sq) {
                                        for (uint32_t h = 0u; h < 4u; ++h) {
                                            const float wh = w_raw[(q0 + sq) * 4u + h];
                                            for (uint32_t c = 0u; c < 16u; ++c) {
                                                wb[(sq * 4u + h) * 16u + c] = wh;
                                            }
                                        }
                                    }
                                    std::vector<uint16_t> q52(2u * s_ng * 512u, 0u);
                                    for (uint32_t qq = 0u; qq < 2u; ++qq) {
                                        for (uint32_t gi = 0u; gi < s_ng; ++gi) {
                                            for (uint32_t f = 0u; f < 4u; ++f) {
                                                for (uint32_t r = 0u; r < 8u; ++r) {
                                                    const uint32_t rr = gi * 8u + r;
                                                    if (rr < s_nt * 4u) {
                                                        std::memcpy(&q52[((qq * s_ng + gi) * 4u + f) * 128u + r * 16u],
                                                                    &q_rm[(q0 * 4u + rr) * 128u + qq * 64u + f * 16u],
                                                                    32u);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    sess.write_l1(0u, root, kQ52L1, reinterpret_cast<const uint8_t *>(q52.data()),
                                                  q52.size() * 2u);
                                    sess.write_l1(0u, root, kWL1, reinterpret_cast<const uint8_t *>(wb.data()),
                                                  wb.size() * 4u);
                                    NcPfMixerDesc m52{};
                                    m52.mode = mode;
                                    m52.p0 = num_blks;
                                    m52.p1 = s_ng;
                                    m52.p2 = 2176u;
                                    m52.p3 = s_npk * 256u;
                                    m52.addr0 = kQ52L1;
                                    m52.addr1 = kKidxL1;
                                    m52.addr2 = kOut52L1;
                                    m52.addr4 = kWL1;
                                    sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR,
                                                  reinterpret_cast<const uint8_t *>(&m52), sizeof(m52));
                                    exec_unit_op(NC_PF_TRISC_DSA_IDX_BMM);
                                    cyc52 += sess.read_l1_u32(
                                        0u, root, NC_PF_MIXER_OP_ADDR + offsetof(NcPfMixerDesc, reserved));
                                    std::vector<float> sub_f(num_blks * s_npk * 64u);
                                    sess.read_l1(0u, root, kOut52L1, reinterpret_cast<uint8_t *>(sub_f.data()),
                                                 sub_f.size() * 4u);
                                    for (uint32_t b = 0u; b < num_blks; ++b) {
                                        for (uint32_t sq = 0u; sq < s_nt; ++sq) {
                                            std::memcpy(&ref_f[b * n_packs * 64u + (q0 + sq) * 16u],
                                                        &sub_f[b * s_npk * 64u + sq * 16u], 64u);
                                        }
                                    }
                                }

                                // Tile Head-Major Q_75 + packed W_75 for 75u!
                                std::vector<uint16_t> q75(8u * n_grp * 128u, 0u);
                                for (uint32_t k = 0u; k < 8u; ++k) {
                                    for (uint32_t pk = 0u; pk < n_full_q; ++pk) {
                                        for (uint32_t h = 0u; h < 4u; ++h) {
                                            for (uint32_t sq = 0u; sq < 4u; ++sq) {
                                                const uint32_t q = pk * 4u + sq;
                                                if (q < n_tok) {
                                                    std::memcpy(&q75[(k * n_grp * 8u + pk * 16u + h * 4u + sq) * 16u],
                                                                &q_rm[(q * 4u + h) * 128u + k * 16u], 32u);
                                                }
                                            }
                                        }
                                    }
                                    if (has_tail != 0u) {
                                        for (uint32_t sq = 0u; sq < 2u; ++sq) {
                                            const uint32_t q = n_full_q * 4u + sq;
                                            if (q < n_tok) {
                                                for (uint32_t h = 0u; h < 4u; ++h) {
                                                    std::memcpy(
                                                        &q75[(k * n_grp * 8u + n_full_q * 16u + sq * 4u + h) * 16u],
                                                        &q_rm[(q * 4u + h) * 128u + k * 16u], 32u);
                                                }
                                            }
                                        }
                                    }
                                }
                                std::vector<float> w75(n_packs * 8u * 16u, 0.0f);
                                for (uint32_t pk = 0u; pk < n_full_q; ++pk) {
                                    for (uint32_t sq = 0u; sq < 4u; ++sq) {
                                        const uint32_t q = pk * 4u + sq;
                                        const float w0 = (q < n_tok) ? (0.5f * w_raw[q * 4u + 0u]) : 0.0f;
                                        const float w1 = (q < n_tok) ? (0.5f * w_raw[q * 4u + 1u]) : 0.0f;
                                        const float w2 = (q < n_tok) ? (0.5f * w_raw[q * 4u + 2u]) : 0.0f;
                                        const float w3 = (q < n_tok) ? (0.5f * w_raw[q * 4u + 3u]) : 0.0f;
                                        for (uint32_t c = 0u; c < 16u; c += 2u) {
                                            w75[(pk * 8u + sq) * 16u + c + 0u] = w0;
                                            w75[(pk * 8u + sq) * 16u + c + 1u] = w1;
                                            w75[(pk * 8u + 4u + sq) * 16u + c + 0u] = w2;
                                            w75[(pk * 8u + 4u + sq) * 16u + c + 1u] = w3;
                                        }
                                    }
                                }
                                if (has_tail != 0u) {
                                    for (uint32_t sq = 0u; sq < 2u; ++sq) {
                                        const uint32_t q = n_full_q * 4u + sq;
                                        for (uint32_t h = 0u; h < 4u; ++h) {
                                            const float wh = (q < n_tok) ? w_raw[q * 4u + h] : 0.0f;
                                            for (uint32_t c = 0u; c < 16u; ++c) {
                                                w75[(n_full_q * 8u + sq * 4u + h) * 16u + c] = wh;
                                            }
                                        }
                                    }
                                }
                                sess.write_l1(0u, root, kQ75L1, reinterpret_cast<const uint8_t *>(q75.data()),
                                              q75.size() * 2u);
                                sess.write_l1(0u, root, kW75L1, reinterpret_cast<const uint8_t *>(w75.data()),
                                              w75.size() * 4u);

                                NcPfMixerDesc m75{};
                                m75.mode = mode;
                                m75.p0 = num_blks;
                                m75.p1 = n_grp;
                                m75.p2 = 2176u;
                                m75.p3 = out_stride;
                                m75.addr0 = kQ75L1;
                                m75.addr1 = kKidxL1;
                                m75.addr2 = kOut75L1;
                                m75.addr4 = kW75L1;
                                sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m75),
                                              sizeof(m75));
                                exec_unit_op(NC_PF_TRISC_DSA_IDX_BMM_64);
                                const uint32_t cyc75 =
                                    sess.read_l1_u32(0u, root, NC_PF_MIXER_OP_ADDR + offsetof(NcPfMixerDesc, reserved));

                                const uint32_t n_f = num_blks * n_packs * 64u;
                                std::vector<float> got_f(n_f);
                                sess.read_l1(0u, root, kOut75L1, reinterpret_cast<uint8_t *>(got_f.data()), n_f * 4u);
                                float max_abs = 0.0f;
                                double num = 0.0, den = 0.0;
                                uint32_t neg0_bad = 0u;
                                const bool is_hmax4 = (mode & 64u) != 0u;
                                static constexpr uint32_t kH4Lanes[4] = {0u, 1u, 8u, 9u};
                                for (uint32_t b = 0u; b < num_blks; ++b) {
                                    for (uint32_t q = 0u; q < n_tok; ++q) {
                                        const uint32_t base_q = b * n_packs * 64u + q * 16u;
                                        if (is_hmax4) {
                                            for (uint32_t li : kH4Lanes) {
                                                const float a = ref_f[base_q + li];
                                                const float c = got_f[base_q + li];
                                                uint32_t cu = 0u;
                                                std::memcpy(&cu, &c, 4u);
                                                if (cu == 0x80000000u) {
                                                    ++neg0_bad;
                                                }
                                                max_abs = std::max(max_abs, std::fabs(a - c));
                                                num += double(a - c) * double(a - c);
                                                den += double(a) * double(a);
                                            }
                                        } else {
                                            for (uint32_t k = 0u; k < 16u; ++k) {
                                                const float a = ref_f[base_q + k];
                                                const float c = got_f[base_q + k];
                                                uint32_t cu = 0u;
                                                std::memcpy(&cu, &c, 4u);
                                                if (cu == 0x80000000u) {
                                                    ++neg0_bad;
                                                }
                                                max_abs = std::max(max_abs, std::fabs(a - c));
                                                num += double(a - c) * double(a - c);
                                                den += double(a) * double(a);
                                            }
                                        }
                                    }
                                }
                                const double rel = std::sqrt(num / std::max(den, 1e-30));
                                const bool pass = (rel <= 1e-5 && max_abs <= 1e-5f && neg0_bad == 0u);
                                std::printf("  [DSA_IDX_BMM_64(75) %s] 52u=%u cyc (%.0f/blk) -> 75u=%u cyc (%.0f/blk) "
                                            "speedup=%.2fx max=%.3e rel=%.3e neg0=%u %s\n",
                                            tag, cyc52, double(cyc52) / num_blks, cyc75, double(cyc75) / num_blks,
                                            double(cyc52) / std::max(double(cyc75), 1.0), max_abs, rel, neg0_bad,
                                            pass ? "PASS" : "FAIL");
                                return pass;
                            };

                            bool ok_idx64 = true;
                            ok_idx64 &= run_idx_cmp("B32_T12_sc", 32u, 12u, 2u);
                            ok_idx64 &= run_idx_cmp("B32_T12_h4", 32u, 12u, 66u);
                            ok_idx64 &= run_idx_cmp("B24_T16_sc", 24u, 16u, 2u);
                            ok_idx64 &= run_idx_cmp("B24_T16_h4", 24u, 16u, 66u);
                            ok_idx64 &= run_idx_cmp("B24_T17_h4", 24u, 17u, 66u);
                            ok_idx64 &= run_idx_cmp("B24_T18_sc", 24u, 18u, 2u);
                            ok_idx64 &= run_idx_cmp("B24_T18_h4", 24u, 18u, 66u);
                            ok_idx64 &= run_idx_cmp("B5_T1_tail", 5u, 1u, 2u);
                            ok_idx64 &= run_idx_cmp("B7_T14_tail", 7u, 14u, 66u);
                            ok_idx64 &= run_idx_cmp("B5_T17_tail", 5u, 17u, 66u);
                            ok_bwr &= ok_idx64;
                        }

                        // 5. Track B Leap 2: Cycle-timed 1-chip DSA_MQA_G16 (76u) vs 4x DSA_MQA_FAST (53u)
                        {
                            constexpr uint32_t kBkv = 24u;
                            constexpr uint32_t kGnt = 16u;
                            constexpr uint32_t kNrg = 8u;
                            constexpr uint32_t kKvL1 = NC_PF_X_ACT_ADDR;              // 0x050000: 24 x 8,704 B
                            constexpr uint32_t kStateL1 = NC_PF_W_RING_ADDR;          // 0x0B0000: 73,728 B
                            constexpr uint32_t kQL1 = NC_PF_W_RING_ADDR + 0x12000u;   // 0x0C2000: 32 KiB
                            constexpr uint32_t kOutL1 = NC_PF_W_RING_ADDR + 0x1A000u; // 0x0CA000: 32 KiB
                            constexpr uint32_t kP53L1 = NC_PF_W_RING_ADDR + 0x22000u; // 0x0D2000: 4 KiB
                            constexpr uint32_t kInfo53L1 = NC_PF_W_RING_ADDR + 0x24000u; // 0x0D4000: 256 B
                            constexpr uint32_t kSbufL1 = NC_PF_SCRATCH_ADDR;          // 0x0F4000: 96 KiB
                            constexpr uint32_t kUm76L1 = NC_PF_SCRATCH_ADDR + 0x18000u; // 0x10C000: 1 KiB
                            constexpr uint32_t kMask53L1 = NC_PF_SCRATCH_ADDR;        // 0x0F4000: 24 KiB (disjoint run)

                            uint32_t rng = 0x243F6A88u;
                            auto rnd_mqa = [&]() -> float {
                                rng = rng * 1664525u + 1013904223u;
                                return (float(int32_t(rng)) / 2147483648.0f) * 1.25f;
                            };
                            std::vector<uint16_t> q_rm(kGnt * 4u * 256u);
                            for (auto &v : q_rm) {
                                v = nc_math::f32_to_bf16(rnd_mqa());
                            }
                            std::vector<uint8_t> kv_bfp8(kBkv * 8704u, 0u);
                            std::vector<uint16_t> kt(16u * 256u), vt(16u * 256u), kit(16u * 128u, 0u);
                            std::vector<uint8_t> blk_tmp(NC_DSA_BLK_BYTES, 0u);
                            for (uint32_t b = 0u; b < kBkv; ++b) {
                                for (auto &v : kt) {
                                    v = nc_math::f32_to_bf16(rnd_mqa());
                                }
                                for (auto &v : vt) {
                                    v = nc_math::f32_to_bf16(rnd_mqa());
                                }
                                nc_dsa_util::pack_bfp8_16tok_kv_idx_int(kt.data(), vt.data(), kit.data(),
                                                                        blk_tmp.data());
                                std::memcpy(kv_bfp8.data() + b * 8704u, blk_tmp.data(), 8704u);
                            }
                            // Mix full 0xFFFF, partial random masks, all-0 per-query masks, and causal last block!
                            std::vector<uint16_t> um16(kBkv * 16u, 0u);
                            for (uint32_t b = 0u; b < kBkv; ++b) {
                                for (uint32_t q = 0u; q < kGnt; ++q) {
                                    if (b == 0u || b == 12u) {
                                        um16[b * 16u + q] = 0xFFFFu;
                                    } else if (b == kBkv - 1u) {
                                        um16[b * 16u + q] = uint16_t((1u << (q + 1u)) - 1u);
                                    } else if (((b + q) & 3u) == 0u) {
                                        um16[b * 16u + q] = 0u;
                                    } else {
                                        rng = rng * 1664525u + 1013904223u;
                                        um16[b * 16u + q] = uint16_t(((rng >> 16) & 0xFFFFu) | 1u);
                                    }
                                }
                            }
                            sess.write_l1(0u, root, kKvL1, kv_bfp8.data(), kv_bfp8.size());

                            // Reference: 4x NC_PF_TRISC_DSA_MQA_FAST (53u) across 4 sub-tiles of 4 tokens
                            std::vector<uint16_t> ref_o(kGnt * 4u * 256u, 0u);
                            uint32_t cyc53_tot = 0u;
                            for (uint32_t st = 0u; st < 4u; ++st) {
                                std::vector<uint16_t> q_st(16u * 256u, 0u);
                                nc_dsa_util::tile_q_bf16(q_rm.data() + st * 4u * 4u * 256u, 16u, 256u, false,
                                                         q_st.data());
                                sess.write_l1(0u, root, kQL1, reinterpret_cast<const uint8_t *>(q_st.data()),
                                              q_st.size() * 2u);
                                std::vector<uint32_t> info;
                                std::vector<uint32_t> masks;
                                uint32_t n_msk = 0u;
                                for (uint32_t b = 0u; b < kBkv; ++b) {
                                    const uint16_t *mr = um16.data() + b * 16u + st * 4u;
                                    const uint32_t rg = ((mr[0] | mr[1]) ? 1u : 0u) | ((mr[2] | mr[3]) ? 2u : 0u);
                                    if (rg == 0u) {
                                        continue;
                                    }
                                    bool all_full = true;
                                    for (uint32_t q = 0u; q < 4u; ++q) {
                                        if ((rg & (1u << (q >> 1))) != 0u && mr[q] != 0xFFFFu) {
                                            all_full = false;
                                            break;
                                        }
                                    }
                                    uint32_t m_slot = 0u, m_flag = 0u;
                                    if (!all_full) {
                                        m_slot = n_msk++;
                                        m_flag = 2u;
                                        masks.resize(n_msk * 256u, 0u);
                                        for (uint32_t q = 0u; q < 4u; ++q) {
                                            for (uint32_t h = 0u; h < 4u; ++h) {
                                                for (uint32_t k = 0u; k < 16u; ++k) {
                                                    masks[m_slot * 256u + (q * 4u + h) * 16u + k] =
                                                        ((mr[q] >> k) & 1u) ? 0u : 0xF1800000u;
                                                }
                                            }
                                        }
                                    }
                                    info.push_back((m_flag | (rg << 2)) | (b << 8) | (m_slot << 16));
                                }
                                if (!masks.empty()) {
                                    sess.write_l1(0u, root, kMask53L1, reinterpret_cast<const uint8_t *>(masks.data()),
                                                  masks.size() * 4u);
                                }
                                sess.write_l1(0u, root, kInfo53L1, reinterpret_cast<const uint8_t *>(info.data()),
                                              info.size() * 4u);
                                NcPfMixerDesc m53{};
                                m53.mode = 1u | 8u; // norm_bf16=1, batch_mode=1
                                m53.p0 = uint32_t(info.size());
                                m53.p1 = 2u;
                                m53.p2 = 8704u;
                                m53.p3 = kMask53L1;
                                m53.addr0 = kQL1;
                                m53.addr1 = kKvL1;
                                m53.addr2 = kOutL1;
                                m53.addr3 = kStateL1;
                                m53.addr4 = kP53L1;
                                m53.addr5 = kInfo53L1;
                                sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m53),
                                              sizeof(m53));
                                exec_unit_op(NC_PF_TRISC_DSA_MQA_FAST);
                                cyc53_tot +=
                                    sess.read_l1_u32(0u, root, NC_PF_MIXER_OP_ADDR + offsetof(NcPfMixerDesc, reserved));
                                std::vector<uint16_t> out_st(16u * 256u);
                                sess.read_l1(0u, root, kOutL1, reinterpret_cast<uint8_t *>(out_st.data()),
                                             out_st.size() * 2u);
                                for (uint32_t q = 0u; q < 4u; ++q) {
                                    for (uint32_t h = 0u; h < 4u; ++h) {
                                        const uint32_t r = q * 4u + h;
                                        for (uint32_t f = 0u; f < 16u; ++f) {
                                            std::memcpy(&ref_o[((st * 4u + q) * 4u + h) * 256u + f * 16u],
                                                        &out_st[(f * 16u + r) * 16u], 32u);
                                        }
                                    }
                                }
                            }

                            // Tile Q once (k-outer [16][64][16]) for 76u!
                            std::vector<uint16_t> q76(16u * kNrg * 128u, 0u);
                            for (uint32_t k = 0u; k < 16u; ++k) {
                                for (uint32_t r = 0u; r < kGnt * 4u; ++r) {
                                    std::memcpy(&q76[(k * kNrg * 8u + r) * 16u], &q_rm[r * 256u + k * 16u], 32u);
                                }
                            }
                            sess.write_l1(0u, root, kQL1, reinterpret_cast<const uint8_t *>(q76.data()),
                                          q76.size() * 2u);
                            sess.write_l1(0u, root, kUm76L1, reinterpret_cast<const uint8_t *>(um16.data()),
                                          um16.size() * 2u);

                            auto read_76_out = [&](uint32_t g_nt, uint32_t n_rg) {
                                std::vector<uint16_t> raw(4u * n_rg * 512u);
                                sess.read_l1(0u, root, kOutL1, reinterpret_cast<uint8_t *>(raw.data()),
                                             raw.size() * 2u);
                                std::vector<uint16_t> rm(g_nt * 4u * 256u);
                                for (uint32_t q = 0u; q < g_nt; ++q) {
                                    for (uint32_t h = 0u; h < 4u; ++h) {
                                        const uint32_t r = q * 4u + h;
                                        for (uint32_t f = 0u; f < 16u; ++f) {
                                            std::memcpy(&rm[(r) * 256u + f * 16u],
                                                        &raw[(f * n_rg * 8u + r) * 16u], 32u);
                                        }
                                    }
                                }
                                return rm;
                            };
                            auto cmp_bf16 = [](const std::vector<uint16_t> &a, const std::vector<uint16_t> &b,
                                               float &max_abs) -> double {
                                max_abs = 0.0f;
                                double num = 0.0, den = 0.0;
                                for (size_t i = 0u; i < a.size(); ++i) {
                                    const float fa = nc_math::bf16_to_f32(a[i]);
                                    const float fb = nc_math::bf16_to_f32(b[i]);
                                    max_abs = std::max(max_abs, std::fabs(fa - fb));
                                    num += double(fa - fb) * double(fa - fb);
                                    den += double(fa) * double(fa);
                                }
                                return std::sqrt(num / std::max(den, 1e-30));
                            };

                            // 5a. Single-batch B_kv=24 G=16 run
                            NcPfMixerDesc m76{};
                            m76.mode = 1u; // norm_bf16=1
                            m76.p0 = kBkv;
                            m76.p1 = kNrg;
                            m76.p2 = 8704u;
                            m76.p3 = kGnt;
                            m76.addr0 = kQL1;
                            m76.addr1 = kKvL1;
                            m76.addr2 = kOutL1;
                            m76.addr3 = kStateL1;
                            m76.addr4 = kSbufL1;
                            m76.addr5 = kUm76L1;
                            sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m76),
                                          sizeof(m76));
                            exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                            const uint32_t cyc76 =
                                sess.read_l1_u32(0u, root, NC_PF_MIXER_OP_ADDR + offsetof(NcPfMixerDesc, reserved));
                            const auto got_1b = read_76_out(kGnt, kNrg);
                            float max_1b = 0.0f;
                            const double rel_1b = cmp_bf16(ref_o, got_1b, max_1b);

                            // 5b. 2-batch split (12 save_state + 12 load_state|norm_bf16) -> verify state persistence!
                            m76.mode = 4u; // save_state
                            m76.p0 = 12u;
                            m76.addr1 = kKvL1;
                            m76.addr5 = kUm76L1;
                            sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m76),
                                          sizeof(m76));
                            exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);

                            m76.mode = 1u | 2u; // norm_bf16 | load_state
                            m76.p0 = 12u;
                            m76.addr1 = kKvL1 + 12u * 8704u;
                            m76.addr5 = kUm76L1 + 12u * 32u;
                            sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m76),
                                          sizeof(m76));
                            exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                            const auto got_2b = read_76_out(kGnt, kNrg);
                            float max_2b = 0.0f;
                            const double rel_2b = cmp_bf16(got_1b, got_2b, max_2b);

                            // 5c. p_cnt=0 flush edge case (12 save + 0 flush vs 12 single-batch)
                            m76.mode = 1u;
                            m76.p0 = 12u;
                            m76.addr1 = kKvL1;
                            m76.addr5 = kUm76L1;
                            sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m76),
                                          sizeof(m76));
                            exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                            const auto ref_12 = read_76_out(kGnt, kNrg);

                            m76.mode = 4u;
                            sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m76),
                                          sizeof(m76));
                            exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                            m76.mode = 1u | 2u;
                            m76.p0 = 0u;
                            sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m76),
                                          sizeof(m76));
                            exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                            const auto got_0f = read_76_out(kGnt, kNrg);
                            float max_0f = 0.0f;
                            const double rel_0f = cmp_bf16(ref_12, got_0f, max_0f);

                            // 5d. BF16 boundary block test (is_bf16=8u, p_cnt=3, g_nt=9 [n_rg=5]) vs CPU FP32 ref!
                            constexpr uint32_t kBfGnt = 9u;
                            constexpr uint32_t kBfNrg = 5u;
                            constexpr uint32_t kBfCnt = 3u;
                            std::vector<uint16_t> kv_bf16(kBfCnt * 8192u, 0u);
                            std::vector<float> k_ref(kBfCnt * 16u * 256u), v_ref(kBfCnt * 16u * 256u);
                            for (uint32_t b = 0u; b < kBfCnt; ++b) {
                                std::vector<uint16_t> kb(16u * 256u), vb(16u * 256u);
                                for (uint32_t i = 0u; i < 16u * 256u; ++i) {
                                    kb[i] = nc_math::f32_to_bf16(rnd_mqa());
                                    vb[i] = nc_math::f32_to_bf16(rnd_mqa());
                                    k_ref[b * 16u * 256u + i] = nc_math::bf16_to_f32(kb[i]);
                                    v_ref[b * 16u * 256u + i] = nc_math::bf16_to_f32(vb[i]);
                                }
                                nc_dsa_util::repack_bf16_16row_to_faces(kb.data(), 256u, &kv_bf16[b * 8192u]);
                                nc_dsa_util::repack_bf16_16row_to_faces(vb.data(), 256u, &kv_bf16[b * 8192u + 4096u]);
                            }
                            std::vector<uint16_t> q_bf(16u * kBfNrg * 128u, 0u);
                            for (uint32_t k = 0u; k < 16u; ++k) {
                                for (uint32_t r = 0u; r < kBfGnt * 4u; ++r) {
                                    std::memcpy(&q_bf[(k * kBfNrg * 8u + r) * 16u], &q_rm[r * 256u + k * 16u], 32u);
                                }
                            }
                            sess.write_l1(0u, root, kKvL1, reinterpret_cast<const uint8_t *>(kv_bf16.data()),
                                          kv_bf16.size() * 2u);
                            sess.write_l1(0u, root, kQL1, reinterpret_cast<const uint8_t *>(q_bf.data()),
                                          q_bf.size() * 2u);
                            NcPfMixerDesc mbf{};
                            mbf.mode = 1u | 8u; // norm_bf16 | is_bf16
                            mbf.p0 = kBfCnt;
                            mbf.p1 = kBfNrg;
                            mbf.p2 = 16384u;
                            mbf.p3 = kBfGnt;
                            mbf.addr0 = kQL1;
                            mbf.addr1 = kKvL1;
                            mbf.addr2 = kOutL1;
                            mbf.addr3 = kStateL1;
                            mbf.addr4 = kSbufL1;
                            mbf.addr5 = kUm76L1;
                            sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&mbf),
                                          sizeof(mbf));
                            exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                            const auto got_bf = read_76_out(kBfGnt, kBfNrg);
                            std::vector<uint16_t> ref_bf(kBfGnt * 4u * 256u, 0u);
                            for (uint32_t q = 0u; q < kBfGnt; ++q) {
                                for (uint32_t h = 0u; h < 4u; ++h) {
                                    const uint32_t r = q * 4u + h;
                                    std::vector<float> sc(kBfCnt * 16u, -1e30f);
                                    float mx = -1e30f;
                                    for (uint32_t b = 0u; b < kBfCnt; ++b) {
                                        const uint16_t m = um16[b * 16u + q];
                                        for (uint32_t t = 0u; t < 16u; ++t) {
                                            if (((m >> t) & 1u) == 0u) {
                                                continue;
                                            }
                                            float dot = 0.0f;
                                            for (uint32_t d = 0u; d < 256u; ++d) {
                                                dot += nc_math::bf16_to_f32(q_rm[r * 256u + d]) *
                                                       k_ref[(b * 16u + t) * 256u + d];
                                            }
                                            const float s = dot * 0.0625f;
                                            sc[b * 16u + t] = s;
                                            mx = std::max(mx, s);
                                        }
                                    }
                                    float sum_p = 0.0f;
                                    std::vector<float> p(kBfCnt * 16u, 0.0f);
                                    for (uint32_t i = 0u; i < kBfCnt * 16u; ++i) {
                                        if (sc[i] > -1e20f) {
                                            p[i] = std::exp(sc[i] - mx);
                                            sum_p += p[i];
                                        }
                                    }
                                    const float inv_s = (sum_p > 0.0f) ? (1.0f / sum_p) : 0.0f;
                                    for (uint32_t d = 0u; d < 256u; ++d) {
                                        float acc = 0.0f;
                                        for (uint32_t i = 0u; i < kBfCnt * 16u; ++i) {
                                            acc += p[i] * v_ref[i * 256u + d];
                                        }
                                        ref_bf[r * 256u + d] = nc_math::f32_to_bf16(acc * inv_s);
                                    }
                                }
                            }
                            float max_bf = 0.0f;
                            const double rel_bf = cmp_bf16(ref_bf, got_bf, max_bf);
                            const bool ok_mqa76 =
                                (rel_1b <= 6e-3 && rel_2b <= 3e-3 && rel_0f <= 1e-3 && rel_bf <= 1e-2);
                            ok_bwr &= ok_mqa76;
                            std::printf("  [DSA_MQA_G16(76) B24_G16] 4x53u=%u cyc (%.0f/blk) -> 76u=%u cyc (%.0f/blk) "
                                        "speedup=%.2fx rel(1b=%.3e 2b=%.3e 0f=%.3e bf16=%.3e) %s\n",
                                        cyc53_tot, double(cyc53_tot) / kBkv, cyc76, double(cyc76) / kBkv,
                                        double(cyc53_tot) / std::max(double(cyc76), 1.0), rel_1b, rel_2b, rel_0f,
                                        rel_bf, ok_mqa76 ? "PASS" : "FAIL");

                            // 5e-0. Full-batch SOLO (n_rg=2, B=24) vs DENSE (n_rg=8, B=24) throughput benchmark!
                            sess.write_l1(0u, root, kKvL1, kv_bfp8.data(), kv_bfp8.size());
                            sess.write_l1(0u, root, kQL1, reinterpret_cast<const uint8_t *>(q76.data()),
                                          q76.size() * 2u);
                            {
                                NcPfMixerDesc ms{};
                                ms.mode = 1u;
                                ms.p0 = kBkv;
                                ms.p1 = 2u | (kNrg << 8) | (2u << 16); // solo[1]: rg 2..3 (q 4..7)
                                ms.p2 = 8704u;
                                ms.p3 = kGnt;
                                ms.addr0 = kQL1;
                                ms.addr1 = kKvL1;
                                ms.addr2 = kOutL1;
                                ms.addr3 = kStateL1;
                                ms.addr4 = kSbufL1;
                                ms.addr5 = kUm76L1;
                                sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&ms),
                                              sizeof(ms));
                                exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                                const uint32_t cyc_solo =
                                    sess.read_l1_u32(0u, root, NC_PF_MIXER_OP_ADDR + offsetof(NcPfMixerDesc, reserved));
                                const auto got_solo = read_76_out(kGnt, kNrg);
                                // Verify solo[1] (q 4..7) matches full got_1b bit-exact!
                                uint32_t solo_bad = 0u;
                                for (uint32_t q = 4u; q < 8u; ++q) {
                                    for (uint32_t i = 0u; i < 4u * 256u; ++i) {
                                        if (got_solo[q * 1024u + i] != got_1b[q * 1024u + i]) {
                                            ++solo_bad;
                                        }
                                    }
                                }
                                const bool ok_solo = (solo_bad == 0u);
                                ok_bwr &= ok_solo;
                                std::printf("  [DSA_MQA_G16(76) B24_SOLO_rg2] dense8=%u cyc (%.0f/blk) -> solo2=%u cyc "
                                            "(%.0f/blk) speedup=%.2fx bit_diff=%u %s\n",
                                            cyc76, double(cyc76) / kBkv, cyc_solo, double(cyc_solo) / kBkv,
                                            double(cyc76) / std::max(double(cyc_solo), 1.0), solo_bad,
                                            ok_solo ? "PASS" : "FAIL");
                            }

                            // 5e. Wave 2 Leap B1: 70%-sparse G=16 bucketed test (solo[0..3] + pair_lo + pair_hi + shared + bnd!)
                            {
                                constexpr uint32_t kSpBlks = 24u;
                                // Blocks 0..19: 5 solo0, 4 solo1, 3 solo2, 3 solo3, 2 pair_lo, 2 pair_hi, 3 shared, 2 bnd!
                                static constexpr uint8_t kStPat[kSpBlks] = {
                                    1u, 1u, 1u, 1u, 1u, // 0..4:   solo[0] (rg 0..1)
                                    2u, 2u, 2u, 2u,     // 5..8:   solo[1] (rg 2..3)
                                    4u, 4u, 4u,         // 9..11:  solo[2] (rg 4..5)
                                    8u, 8u, 8u,         // 12..14: solo[3] (rg 6..7)
                                    3u, 3u,             // 15..16: pair_lo (rg 0..3)
                                    12u, 12u,           // 17..18: pair_hi (rg 4..7)
                                    5u, 10u, 15u,       // 19..21: shared  (rg 0..7)
                                    15u, 15u            // 22..23: final boundary batch (rg 0..7, norm_bf16=1)
                                };
                                std::vector<uint16_t> sp_um(kSpBlks * 16u, 0u);
                                for (uint32_t b = 0u; b < kSpBlks; ++b) {
                                    const uint32_t pat = kStPat[b];
                                    for (uint32_t q = 0u; q < kGnt; ++q) {
                                        if (((pat >> (q >> 2)) & 1u) == 0u) {
                                            sp_um[b * 16u + q] = 0u;
                                        } else if (b == kSpBlks - 1u) {
                                            sp_um[b * 16u + q] = uint16_t((1u << (q + 1u)) - 1u);
                                        } else if (((b + q) & 3u) == 0u) {
                                            sp_um[b * 16u + q] = 0xFFFFu;
                                        } else {
                                            rng = rng * 1664525u + 1013904223u;
                                            sp_um[b * 16u + q] = uint16_t(((rng >> 16) & 0xFFFFu) | 1u);
                                        }
                                    }
                                }
                                // Reload dense BFP8 KV (24 blks) + full G=16 Q into L1
                                sess.write_l1(0u, root, kKvL1, kv_bfp8.data(), kv_bfp8.size());
                                sess.write_l1(0u, root, kQL1, reinterpret_cast<const uint8_t *>(q76.data()),
                                              q76.size() * 2u);
                                sess.write_l1(0u, root, kUm76L1, reinterpret_cast<const uint8_t *>(sp_um.data()),
                                              sp_um.size() * 2u);

                                // Dense unbucketed 76u reference on exact same sp_um (single launch, n_rg=8)
                                NcPfMixerDesc m_ref{};
                                m_ref.mode = 1u;
                                m_ref.p0 = kSpBlks;
                                m_ref.p1 = kNrg;
                                m_ref.p2 = 8704u;
                                m_ref.p3 = kGnt;
                                m_ref.addr0 = kQL1;
                                m_ref.addr1 = kKvL1;
                                m_ref.addr2 = kOutL1;
                                m_ref.addr3 = kStateL1;
                                m_ref.addr4 = kSbufL1;
                                m_ref.addr5 = kUm76L1;
                                sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&m_ref),
                                              sizeof(m_ref));
                                exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                                const uint32_t cyc_unb =
                                    sess.read_l1_u32(0u, root, NC_PF_MIXER_OP_ADDR + offsetof(NcPfMixerDesc, reserved));
                                const auto ref_sp = read_76_out(kGnt, kNrg);

                                // Poison kStateL1 with NaN (0x7FC00000) to prove mixed local_inited is 100% NaN-immune!
                                std::vector<uint32_t> nan_st(73728u / 4u, 0x7FC00000u);
                                sess.write_l1(0u, root, kStateL1, reinterpret_cast<const uint8_t *>(nan_st.data()),
                                              nan_st.size() * 4u);

                                // Bucketed execution: solo[0..3], pair_lo, pair_hi, shared, then boundary finalize!
                                // Also skip solo[1] before pair_lo to force mixed local_inited (rg0..1=1, rg2..3=0)!
                                struct SpStep {
                                    uint32_t b0, cnt, rg0, nrg;
                                    bool norm;
                                };
                                static constexpr SpStep kSteps[] = {
                                    {0u, 5u, 0u, 2u, false},   // solo[0]: rg 0..1 initialized
                                    {15u, 2u, 0u, 4u, false},  // pair_lo: MIXED local_inited (0x03 -> rg 2..3 fresh!)
                                    {5u, 4u, 2u, 2u, false},   // solo[1]: rg 2..3 already initialized
                                    {9u, 3u, 4u, 2u, false},   // solo[2]: rg 4..5 fresh
                                    {17u, 2u, 4u, 4u, false},  // pair_hi: MIXED local_inited (rg 4..5=1, 6..7=0!)
                                    {12u, 3u, 6u, 2u, false},  // solo[3]: rg 6..7 initialized
                                    {19u, 3u, 0u, 8u, false},  // shared: all 8 initialized
                                    {22u, 2u, 0u, 8u, true},   // boundary finalize: norm_bf16=1
                                };
                                uint32_t rg_mask = 0u;
                                uint32_t cyc_bkt = 0u;
                                for (const auto &st : kSteps) {
                                    NcPfMixerDesc mb{};
                                    mb.mode = (st.norm ? 1u : 4u) | 32u | (rg_mask << 8);
                                    mb.p0 = st.cnt;
                                    mb.p1 = st.nrg | (kNrg << 8) | (st.rg0 << 16);
                                    mb.p2 = 8704u;
                                    mb.p3 = kGnt;
                                    mb.addr0 = kQL1;
                                    mb.addr1 = kKvL1 + st.b0 * 8704u;
                                    mb.addr2 = kOutL1;
                                    mb.addr3 = kStateL1;
                                    mb.addr4 = kSbufL1;
                                    mb.addr5 = kUm76L1 + st.b0 * 32u;
                                    sess.write_l1(0u, root, NC_PF_MIXER_OP_ADDR, reinterpret_cast<const uint8_t *>(&mb),
                                                  sizeof(mb));
                                    exec_unit_op(NC_PF_TRISC_DSA_MQA_G16);
                                    cyc_bkt += sess.read_l1_u32(
                                        0u, root, NC_PF_MIXER_OP_ADDR + offsetof(NcPfMixerDesc, reserved));
                                    rg_mask |= ((1u << st.nrg) - 1u) << st.rg0;
                                }
                                const auto got_sp = read_76_out(kGnt, kNrg);
                                float max_sp = 0.0f;
                                const double rel_sp = cmp_bf16(ref_sp, got_sp, max_sp);
                                const bool ok_sp = (rel_sp <= 3e-3);
                                ok_bwr &= ok_sp;
                                std::printf("  [DSA_MQA_G16(76) SPARSE70_BKT] unbkt=%u cyc (%.0f/blk) -> bkt=%u cyc "
                                            "(%.0f/blk) speedup=%.2fx rel=%.3e max=%.3e %s\n",
                                            cyc_unb, double(cyc_unb) / kSpBlks, cyc_bkt, double(cyc_bkt) / kSpBlks,
                                            double(cyc_unb) / std::max(double(cyc_bkt), 1.0), rel_sp, max_sp,
                                            ok_sp ? "PASS" : "FAIL");
                            }
                        }

                        // 4. NCRISC GDP_WY_VTILE (12u): bit-exact V-tile scatter for nt=16 and nt=11
                        for (uint32_t nt : {16u, 11u}) {
                            std::vector<uint16_t> vraw(3u * 1024u, 0x5A5Au);
                            for (uint32_t hh = 0u; hh < 3u; ++hh) {
                                for (uint32_t t = 0u; t < nt; ++t) {
                                    for (uint32_t d = 0u; d < 64u; ++d) {
                                        vraw[hh * 1024u + t * 64u + d] =
                                            uint16_t((hh * 4096u + t * 128u + d + nt * 17u) & 0xFFFFu);
                                    }
                                }
                            }
                            std::vector<uint16_t> ref_vt(3072u, 0u);
                            for (uint32_t t = 0u; t < nt; ++t) {
                                for (uint32_t hh = 0u; hh < 3u; ++hh) {
                                    const uint32_t s = t * 3u + hh;
                                    const uint32_t rb = s >> 4;
                                    const uint32_t r = s & 15u;
                                    for (uint32_t cb_v = 0u; cb_v < 4u; ++cb_v) {
                                        for (uint32_t col = 0u; col < 16u; ++col) {
                                            ref_vt[((cb_v * 3u + rb) * 16u + r) * 16u + col] =
                                                vraw[hh * 1024u + t * 64u + cb_v * 16u + col];
                                        }
                                    }
                                }
                            }
                            constexpr uint32_t kVrawL1 = NC_PF_X_ACT_ADDR;
                            constexpr uint32_t kVtileL1 = NC_PF_X_ACT_ADDR + 0x2000u;
                            std::vector<uint16_t> junk(3072u, 0xBEEFu);
                            sess.write_l1(0u, root, kVrawL1, reinterpret_cast<const uint8_t *>(vraw.data()),
                                          vraw.size() * 2u);
                            sess.write_l1(0u, root, kVtileL1, reinterpret_cast<const uint8_t *>(junk.data()),
                                          junk.size() * 2u);
                            NcPfNcriscMb nmb{};
                            nmb.bs = nt;
                            nmb.src_l1 = kVrawL1;
                            nmb.dst_l1 = kVtileL1;
                            exec_ncrisc(NC_PF_NC_OP_GDP_WY_VTILE, nmb);
                            std::vector<uint16_t> got_vt(3072u, 0u);
                            sess.read_l1(0u, root, kVtileL1, reinterpret_cast<uint8_t *>(got_vt.data()),
                                         got_vt.size() * 2u);
                            uint32_t v_bad = 0u;
                            for (uint32_t i = 0u; i < 3072u; ++i) {
                                if (got_vt[i] != ref_vt[i]) {
                                    ++v_bad;
                                }
                            }
                            const bool vok = (v_bad == 0u);
                            ok_bwr &= vok;
                            std::printf("  [NCRISC GDP_WY_VTILE nt=%u] bit_diff=%u %s\n", nt, v_bad,
                                        vok ? "PASS" : "FAIL");
                        }
                    }

                    // Verify NC_PF_TRISC_SP_WW_WR2 (74u) bit-for-bit vs SP_RS_WW + 2 x SP_WR_BLK(mode=0)
                    {
                        const uint32_t kU = base + 0x00000u;
                        const uint32_t kR = base + 0x10000u;
                        const uint32_t kU5 = base + 0x22000u;
                        const uint32_t kH0 = base + 0x26000u;
                        const uint32_t kH1 = base + 0x2C000u;
                        const uint32_t kAux0 = base + 0x32000u;
                        const uint32_t kAux1 = base + 0x34000u;
                        const float rf[3] = {0.9375f, 0.96875f, 0.953125f};
                        const float wf[3] = {1.125f, 0.625f, 1.375f};
                        const float a0f[3] = {0.75f, 0.375f, 0.5f};
                        const float a1f[3] = {0.25f, 0.875f, 0.625f};

                        for (uint32_t wmode = 0u; wmode < 4u; ++wmode) {
                            for (uint32_t cnt = 1u; cnt <= 3u; cnt += 2u) {
                                std::vector<uint16_t> u_in(2u * 4u * kElems);
                                std::vector<uint16_t> u5_in(2u * kElems);
                                std::vector<uint16_t> r_ww2_in(cnt * 3u * kElems);
                                for (uint32_t b = 0u; b < 2u; ++b) {
                                    for (uint32_t w = 0u; w < 4u; ++w) {
                                        for (uint32_t i = 0u; i < kElems; ++i) {
                                            const float v =
                                                std::sin(0.011f * float(i + 1u) + float(w * 5u + b * 7u + wmode));
                                            u_in[(b * 4u + w) * kElems + i] = nc_math::f32_to_bf16(v * 0.5f);
                                        }
                                    }
                                    for (uint32_t i = 0u; i < kElems; ++i) {
                                        const float v = std::cos(0.015f * float(i + 1u) + float(b * 3u + wmode));
                                        u5_in[b * kElems + i] = nc_math::f32_to_bf16(v * 0.4f);
                                    }
                                }
                                for (uint32_t b = 0u; b < cnt; ++b) {
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        for (uint32_t i = 0u; i < kElems; ++i) {
                                            const float v =
                                                std::sin(0.023f * float(i + 1u) + float(s * 13u + b * 19u));
                                            r_ww2_in[(b * 3u + s) * kElems + i] = nc_math::f32_to_bf16(v * 1.15f);
                                        }
                                    }
                                }

                                std::vector<uint16_t> ref_r(cnt * 3u * kElems);
                                std::vector<uint16_t> ref_h0(cnt * kElems), ref_h1(cnt * kElems);
                                std::vector<uint32_t> ref_s0(cnt * 64u), ref_s1(cnt * 64u);
                                for (uint32_t b = 0u; b < cnt; ++b) {
                                    const uint32_t ub = (cnt > 1u) ? (b & 1u) : 0u;
                                    for (uint32_t w = 0u; w < 4u; ++w) {
                                        sess.write_l1(0u, root, kU + w * 8192u,
                                                      reinterpret_cast<const uint8_t *>(&u_in[(ub * 4u + w) * kElems]),
                                                      8192u);
                                    }
                                    sess.write_l1(0u, root, kU5,
                                                  reinterpret_cast<const uint8_t *>(&u5_in[ub * kElems]), 8192u);
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        const auto *rp =
                                            reinterpret_cast<const uint8_t *>(&r_ww2_in[(b * 3u + s) * kElems]);
                                        sess.write_l1(0u, root, kR + s * 8192u, rp, 8192u);
                                    }
                                    NcPfSpDesc dww{};
                                    dww.mode = wmode;
                                    dww.count = 1u;
                                    dww.src0_l1 = kU5;
                                    for (uint32_t w = 0u; w < 4u; ++w) {
                                        dww.u_l1[w] = kU + w * 8192u;
                                    }
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        dww.r_l1[s] = kR + s * 8192u;
                                        dww.p[s * 2u + 0u] = nc_math::f2u(rf[s]);
                                        dww.p[s * 2u + 1u] = nc_math::f2u(wf[s]);
                                    }
                                    sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dww),
                                                  sizeof(dww));
                                    exec_unit_op(NC_PF_TRISC_SP_RS_WW);
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        sess.read_l1(0u, root, kR + s * 8192u,
                                                     reinterpret_cast<uint8_t *>(&ref_r[(b * 3u + s) * kElems]), 8192u);
                                    }
                                    auto run_wr_ref = [&](const float a_ref[3], uint16_t *h_dst, uint32_t *s_dst) {
                                        NcPfSpDesc dwr{};
                                        dwr.mode = 0u;
                                        dwr.count = 1u;
                                        for (uint32_t s = 0u; s < 3u; ++s) {
                                            dwr.r_l1[s] = kR + s * 8192u;
                                            dwr.p[s] = nc_math::f2u(a_ref[s]);
                                        }
                                        dwr.out0_l1 = kH0;
                                        dwr.aux_l1 = kAux0;
                                        sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dwr),
                                                      sizeof(dwr));
                                        exec_unit_op(NC_PF_TRISC_SP_WR_BLK);
                                        sess.read_l1(0u, root, kH0, reinterpret_cast<uint8_t *>(h_dst), 8192u);
                                        std::vector<uint32_t> aux_tmp(1024u);
                                        sess.read_l1(0u, root, kAux0, reinterpret_cast<uint8_t *>(aux_tmp.data()),
                                                     4096u);
                                        for (uint32_t r = 0u; r < 64u; ++r) {
                                            s_dst[r] = aux_tmp[r * 16u];
                                        }
                                    };
                                    run_wr_ref(a0f, &ref_h0[b * kElems], &ref_s0[b * 64u]);
                                    run_wr_ref(a1f, &ref_h1[b * kElems], &ref_s1[b * 64u]);
                                }

                                for (uint32_t b = 0u; b < ((cnt > 1u) ? 2u : 1u); ++b) {
                                    for (uint32_t w = 0u; w < 4u; ++w) {
                                        sess.write_l1(0u, root, kU + b * 0x8000u + w * 8192u,
                                                      reinterpret_cast<const uint8_t *>(&u_in[(b * 4u + w) * kElems]),
                                                      8192u);
                                    }
                                    sess.write_l1(0u, root, kU5 + b * 0x2000u,
                                                  reinterpret_cast<const uint8_t *>(&u5_in[b * kElems]), 8192u);
                                }
                                for (uint32_t b = 0u; b < cnt; ++b) {
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        const auto *rp =
                                            reinterpret_cast<const uint8_t *>(&r_ww2_in[(b * 3u + s) * kElems]);
                                        sess.write_l1(0u, root, kR + b * 0x6000u + s * 8192u, rp, 8192u);
                                    }
                                }
                                NcPfSpDesc df{};
                                df.mode = wmode;
                                df.count = cnt;
                                df.src0_l1 = kU5;
                                df.out0_l1 = kH0;
                                df.aux_l1 = kAux0;
                                df.out1_l1 = kH1;
                                df.aux1_l1 = kAux1;
                                for (uint32_t w = 0u; w < 4u; ++w) {
                                    df.u_l1[w] = kU + w * 8192u;
                                }
                                for (uint32_t s = 0u; s < 3u; ++s) {
                                    df.r_l1[s] = kR + s * 8192u;
                                    df.p[s * 2u + 0u] = nc_math::f2u(rf[s]);
                                    df.p[s * 2u + 1u] = nc_math::f2u(wf[s]);
                                    df.a[s] = nc_math::f2u(a0f[s]);
                                    df.a1[s] = nc_math::f2u(a1f[s]);
                                }
                                df.w_ready = cnt;
                                df.w_free = 0u;
                                df.o_ready = 0u;
                                df.o_free = cnt + 2u;
                                sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&df),
                                              sizeof(df));
                                exec_unit_op(NC_PF_TRISC_SP_WW_WR2);

                                uint32_t r_d = 0u, h0_d = 0u, s0_d = 0u, h1_d = 0u, s1_d = 0u;
                                for (uint32_t b = 0u; b < cnt; ++b) {
                                    for (uint32_t s = 0u; s < 3u; ++s) {
                                        std::vector<uint16_t> got_r(kElems);
                                        sess.read_l1(0u, root, kR + b * 0x6000u + s * 8192u,
                                                     reinterpret_cast<uint8_t *>(got_r.data()), 8192u);
                                        for (uint32_t i = 0u; i < kElems; ++i) {
                                            if (got_r[i] != ref_r[(b * 3u + s) * kElems + i]) {
                                                ++r_d;
                                            }
                                        }
                                    }
                                    std::vector<uint16_t> gh0(kElems), gh1(kElems);
                                    sess.read_l1(0u, root, kH0 + b * 8192u, reinterpret_cast<uint8_t *>(gh0.data()),
                                                 8192u);
                                    sess.read_l1(0u, root, kH1 + b * 8192u, reinterpret_cast<uint8_t *>(gh1.data()),
                                                 8192u);
                                    for (uint32_t i = 0u; i < kElems; ++i) {
                                        if (gh0[i] != ref_h0[b * kElems + i]) {
                                            ++h0_d;
                                        }
                                        if (gh1[i] != ref_h1[b * kElems + i]) {
                                            ++h1_d;
                                        }
                                    }
                                }
                                for (uint32_t b = (cnt > 2u ? cnt - 2u : 0u); b < cnt; ++b) {
                                    std::vector<uint32_t> g0(1024u), g1(1024u);
                                    const uint32_t aoff = (cnt > 1u) ? ((b & 1u) * 4096u) : 0u;
                                    sess.read_l1(0u, root, kAux0 + aoff, reinterpret_cast<uint8_t *>(g0.data()), 4096u);
                                    sess.read_l1(0u, root, kAux1 + aoff, reinterpret_cast<uint8_t *>(g1.data()), 4096u);
                                    for (uint32_t r = 0u; r < 64u; ++r) {
                                        if (g0[r * 16u] != ref_s0[b * 64u + r]) {
                                            ++s0_d;
                                        }
                                        if (g1[r * 16u] != ref_s1[b * 64u + r]) {
                                            ++s1_d;
                                        }
                                    }
                                }
                                const bool ok_ww2 = (r_d == 0u && h0_d == 0u && s0_d == 0u && h1_d == 0u && s1_d == 0u);
                                ok_bwr &= ok_ww2;
                                std::printf(
                                    "  [SP_WW_WR2 mode=%u cnt=%u] bit_diff(R=%u H0=%u S0=%u H1=%u S1=%u) %s\n", wmode,
                                    cnt, r_d, h0_d, s0_d, h1_d, s1_d, ok_ww2 ? "PASS" : "FAIL");
                            }
                        }
                    }

                    // Verify SP_WR_BLK(mode=1) direct nw_l1 unpack (d.u_l1[1] != 0) bit-exact vs nw_4r_all!
                    {
                        for (uint32_t cnt : {1u, 3u}) {
                            const uint32_t kH = base + 0x00000u;      // cnt x 8 KiB
                            const uint32_t kNw = base + 0x08000u;     // cnt x 256 B
                            const uint32_t kNw4 = base + 0x09000u;    // cnt x 1 KiB
                            const uint32_t kIr = base + 0x0B000u;     // cnt x 256 B
                            const uint32_t kIrP = base + 0x0C000u;    // cnt x 4 B
                            const uint32_t kNwP = base + 0x0C100u;    // cnt x 4 B
                            const uint32_t kOutRef = base + 0x0D000u; // 4 x 8 KiB
                            const uint32_t kOutDir = base + 0x15000u; // 4 x 8 KiB

                            std::vector<uint16_t> h_in(cnt * kElems);
                            std::vector<float> nw_in(cnt * 64u), nw4_in(cnt * 256u), ir_in(cnt * 64u);
                            std::vector<uint32_t> ir_ptrs(cnt), nw_ptrs(cnt);
                            for (uint32_t b = 0u; b < cnt; ++b) {
                                ir_ptrs[b] = kIr + b * 256u;
                                nw_ptrs[b] = kNw + b * 256u;
                                for (uint32_t i = 0u; i < kElems; ++i) {
                                    h_in[b * kElems + i] =
                                        nc_math::f32_to_bf16(std::sin(0.017f * float(i + 1u) + float(b * 9u)) * 1.3f);
                                }
                                for (uint32_t j = 0u; j < 64u; ++j) {
                                    nw_in[b * 64u + j] = 0.5f + 0.3f * std::cos(0.13f * float(j + b * 11u));
                                    ir_in[b * 64u + j] = 0.25f + 0.1f * std::sin(0.09f * float(j + b * 7u));
                                }
                                for (uint32_t f = 0u; f < 4u; ++f) {
                                    for (uint32_t rep = 0u; rep < 4u; ++rep) {
                                        for (uint32_t c = 0u; c < 16u; ++c) {
                                            nw4_in[b * 256u + (f * 4u + rep) * 16u + c] =
                                                nw_in[b * 64u + f * 16u + c];
                                        }
                                    }
                                }
                            }
                            sess.write_l1(0u, root, kH, reinterpret_cast<const uint8_t *>(h_in.data()),
                                          h_in.size() * 2u);
                            sess.write_l1(0u, root, kNw, reinterpret_cast<const uint8_t *>(nw_in.data()),
                                          nw_in.size() * 4u);
                            sess.write_l1(0u, root, kNw4, reinterpret_cast<const uint8_t *>(nw4_in.data()),
                                          nw4_in.size() * 4u);
                            sess.write_l1(0u, root, kIr, reinterpret_cast<const uint8_t *>(ir_in.data()),
                                          ir_in.size() * 4u);
                            sess.write_l1(0u, root, kIrP, reinterpret_cast<const uint8_t *>(ir_ptrs.data()),
                                          ir_ptrs.size() * 4u);
                            sess.write_l1(0u, root, kNwP, reinterpret_cast<const uint8_t *>(nw_ptrs.data()),
                                          nw_ptrs.size() * 4u);

                            NcPfSpDesc dref{};
                            dref.mode = 1u;
                            dref.count = cnt;
                            dref.src0_l1 = kH;
                            dref.src1_l1 = kNw4;
                            dref.aux_l1 = kIr;
                            dref.u_l1[0] = (cnt > 1u) ? kIrP : 0u;
                            dref.u_l1[1] = 0u;
                            dref.out0_l1 = kOutRef;
                            dref.o_free = cnt + 4u;
                            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dref),
                                          sizeof(dref));
                            exec_unit_op(NC_PF_TRISC_SP_WR_BLK);

                            NcPfSpDesc ddir = dref;
                            ddir.src1_l1 = kNw;
                            ddir.u_l1[1] = (cnt > 1u) ? kNwP : 1u;
                            ddir.out0_l1 = kOutDir;
                            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&ddir),
                                          sizeof(ddir));
                            exec_unit_op(NC_PF_TRISC_SP_WR_BLK);

                            std::vector<uint16_t> oref(cnt * kElems), odir(cnt * kElems);
                            sess.read_l1(0u, root, kOutRef, reinterpret_cast<uint8_t *>(oref.data()), oref.size() * 2u);
                            sess.read_l1(0u, root, kOutDir, reinterpret_cast<uint8_t *>(odir.data()), odir.size() * 2u);
                            uint32_t bad = 0u;
                            for (uint32_t i = 0u; i < cnt * kElems; ++i) {
                                if (oref[i] != odir[i]) {
                                    ++bad;
                                }
                            }
                            const bool okd = (bad == 0u);
                            ok_bwr &= okd;
                            std::printf("  [SP_WR_BLK mode=1 direct_nw cnt=%u] bit_diff=%u %s\n", cnt, bad,
                                        okd ? "PASS" : "FAIL");
                        }
                    }

                    // Verify NC_PF_TRISC_GDP_DB_ABLK (77u): exact HiFi4 64-tok x 32-row x 192-K-tile BF16->FP32!
                    {
                        constexpr uint32_t kW = NC_PF_SCRATCH_ADDR + 0x00000u; // 192 KiB
                        constexpr uint32_t kO = NC_PF_SCRATCH_ADDR + 0x30000u; // 8 KiB
                        constexpr uint32_t kX = NC_PF_X_ACT_ADDR;              // 384 KiB
                        std::vector<uint16_t> w_bf(2u * 192u * 256u);
                        std::vector<uint16_t> x_bf(192u * 1024u);
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            for (uint32_t k = 0u; k < 192u; ++k) {
                                for (uint32_t r = 0u; r < 16u; ++r) {
                                    for (uint32_t c = 0u; c < 16u; ++c) {
                                        const float v = std::sin(0.031f * float(k * 16u + c) + float(s * 17u + r * 5u));
                                        w_bf[(s * 192u + k) * 256u + r * 16u + c] = nc_math::f32_to_bf16(v * 0.25f);
                                    }
                                }
                            }
                        }
                        for (uint32_t k = 0u; k < 192u; ++k) {
                            for (uint32_t t = 0u; t < 64u; ++t) {
                                for (uint32_t c = 0u; c < 16u; ++c) {
                                    const float v = std::cos(0.029f * float(k * 16u + c) + float(t * 3u));
                                    x_bf[k * 1024u + t * 16u + c] = nc_math::f32_to_bf16(v * 0.25f);
                                }
                            }
                        }
                        sess.write_l1(0u, root, kW, reinterpret_cast<const uint8_t *>(w_bf.data()), w_bf.size() * 2u);
                        sess.write_l1(0u, root, kX, reinterpret_cast<const uint8_t *>(x_bf.data()), x_bf.size() * 2u);
                        NcGdpOpDesc gd{};
                        gd.addr0 = kW;
                        gd.addr1 = kX;
                        gd.addr2 = kO;
                        gd.w_ready = 192u;
                        sess.write_l1(0u, root, NC_GDP_OP_ADDR, reinterpret_cast<const uint8_t *>(&gd), sizeof(gd));
                        exec_unit_op(NC_PF_TRISC_GDP_DB_ABLK);
                        std::vector<float> got_o(2048u, 0.0f);
                        sess.read_l1(0u, root, kO, reinterpret_cast<uint8_t *>(got_o.data()), got_o.size() * 4u);
                        double max_err = 0.0, num = 0.0, den = 0.0;
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            for (uint32_t t = 0u; t < 64u; ++t) {
                                for (uint32_t r = 0u; r < 16u; ++r) {
                                    double acc = 0.0;
                                    for (uint32_t k = 0u; k < 192u; ++k) {
                                        const uint16_t *wp = &w_bf[(s * 192u + k) * 256u + r * 16u];
                                        const uint16_t *xp = &x_bf[k * 1024u + t * 16u];
                                        for (uint32_t c = 0u; c < 16u; ++c) {
                                            acc += double(nc_math::bf16_to_f32(xp[c])) *
                                                   double(nc_math::bf16_to_f32(wp[c]));
                                        }
                                    }
                                    const double e = std::fabs(double(got_o[s * 1024u + t * 16u + r]) - acc);
                                    if (e > max_err) {
                                        max_err = e;
                                    }
                                    num += e * e;
                                    den += acc * acc;
                                }
                            }
                        }
                        const double rel = std::sqrt(num / std::max(den, 1e-30));
                        // Blackhole HiFi4 FPU internal adder across K=3072 has ~1.5-2.3e-4 rel_rms vs IEEE FP64.
                        const bool okdb = (max_err < 1e-2 && rel < 5e-4);
                        ok_bwr &= okdb;
                        std::printf("  [GDP_DB_ABLK 64x32x3072] max|d|=%.4e rel=%.4e %s\n", max_err, rel,
                                    okdb ? "PASS" : "FAIL");
                    }
                }
                // --- /S5B_V2_PREFILL ---
                // Batched SP_RS_WW (count=3)
                const uint32_t u_ring = base + 0x20000u;   // 2 slots x 0x8000
                const uint32_t rw_ring = base + 0x30000u;  // 3 slots x 0x6000
                for (uint32_t sl = 0u; sl < 2u; ++sl) {
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        std::vector<uint16_t> ub(kElems);
                        for (uint32_t i = 0u; i < kElems; ++i) {
                            ub[i] = nc_math::f32_to_bf16(0.25f * float((sl + c + 1u) & 3u));
                        }
                        sess.write_l1(0u, root, u_ring + sl * 0x8000u + c * 8192u,
                                      reinterpret_cast<const uint8_t *>(ub.data()), 8192u);
                    }
                }
                for (uint32_t sl = 0u; sl < 3u; ++sl) {
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        std::vector<uint16_t> rb(kElems, nc_math::f32_to_bf16(1.0f + 0.5f * float(s)));
                        sess.write_l1(0u, root, rw_ring + sl * 0x6000u + s * 8192u,
                                      reinterpret_cast<const uint8_t *>(rb.data()), 8192u);
                    }
                }
                NcPfSpDesc dbrw{};
                dbrw.mode = 0u;
                dbrw.count = kCnt;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    dbrw.u_l1[c] = u_ring + c * 8192u;
                }
                for (uint32_t s = 0u; s < 3u; ++s) {
                    dbrw.r_l1[s] = rw_ring + s * 8192u;
                }
                dbrw.p[0] = nc_math::f2u(0.5f);
                dbrw.p[1] = nc_math::f2u(1.0f);
                dbrw.p[2] = nc_math::f2u(1.0f);
                dbrw.p[3] = nc_math::f2u(-0.5f);
                dbrw.p[4] = nc_math::f2u(0.25f);
                dbrw.p[5] = nc_math::f2u(0.5f);
                dbrw.w_ready = kCnt;
                dbrw.o_free = kCnt + 4u;
                sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dbrw), sizeof(dbrw));
                exec_unit_op(NC_PF_TRISC_SP_RS_WW);
                float max_brwe = 0.0f;
                for (uint32_t b = 0u; b < kCnt; ++b) {
                    const uint32_t sl = b & 1u;
                    float usum = 0.0f;
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        usum += 0.25f * float((sl + c + 1u) & 3u);
                    }
                    const float rf[3] = {0.5f, 1.0f, 0.25f};
                    const float wf[3] = {1.0f, -0.5f, 0.5f};
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        std::vector<uint16_t> got(kElems);
                        sess.read_l1(0u, root, rw_ring + b * 0x6000u + s * 8192u,
                                     reinterpret_cast<uint8_t *>(got.data()), 8192u);
                        const float ref = rf[s] * (1.0f + 0.5f * float(s)) + wf[s] * usum;
                        max_brwe = std::max(max_brwe, std::fabs(nc_math::bf16_to_f32(got[0]) - ref));
                        max_brwe = std::max(max_brwe, std::fabs(nc_math::bf16_to_f32(got[kElems - 1u]) - ref));
                    }
                }
                const bool ok_brw = ok_bwr && (max_brwe <= 2e-2f);
                unit_ok &= ok_brw;
                std::printf("  [SP batched count=3 WR+RS_WW] bwr=%d max|d|=%.4e %s\n", ok_bwr ? 1 : 0, max_brwe,
                            ok_brw ? "PASS" : "FAIL");
            }
        }
        // Track A Wave 2: Verify NC_PF_TRISC_MOE_EXP_RED (m_rows=44u: mode=0 10-way ExpOut, mode=1 2-way O_blk+shared)
        {
            const uint32_t in_ring = NC_PF_SCRATCH_ADDR + 0x00000u;  // 2 slots x 0x4000
            const uint32_t out_ring = NC_PF_SCRATCH_ADDR + 0x08000u; // 4 slots x 0x2000
            // mode=0: count=2 tokens x 10 experts x 768 BF16 -> exact FP32 sum -> RNE BF16
            std::vector<std::vector<uint16_t>> exp_in(2u, std::vector<uint16_t>(10u * 768u));
            for (uint32_t b = 0u; b < 2u; ++b) {
                for (uint32_t ks = 0u; ks < 10u; ++ks) {
                    for (uint32_t i = 0u; i < 768u; ++i) {
                        exp_in[b][ks * 768u + i] =
                            nc_math::f32_to_bf16(std::sin(float((b * 17u + ks + 1u) * 23u + i * 3u)) * 0.35f);
                    }
                }
                sess.write_l1(0u, root, in_ring + b * 0x4000u, reinterpret_cast<const uint8_t *>(exp_in[b].data()),
                              10u * 768u * 2u);
            }
            NcPfSpDesc dr0{};
            dr0.mode = 0u;
            dr0.count = 2u;
            dr0.src0_l1 = in_ring;
            dr0.out0_l1 = out_ring;
            dr0.w_ready = 2u;
            dr0.o_free = 4u;
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dr0), sizeof(dr0));
            exec_unit_op(44u);
            float max_r0 = 0.0f;
            for (uint32_t b = 0u; b < 2u; ++b) {
                std::vector<uint16_t> got(768u);
                sess.read_l1(0u, root, out_ring + b * 0x0600u, reinterpret_cast<uint8_t *>(got.data()), 1536u);
                for (uint32_t i = 0u; i < 768u; ++i) {
                    float acc = 0.0f;
                    for (uint32_t ks = 0u; ks < 10u; ++ks) {
                        acc += nc_math::bf16_to_f32(exp_in[b][ks * 768u + i]);
                    }
                    const float ref = nc_math::bf16_to_f32(nc_math::f32_to_bf16(acc));
                    max_r0 = std::max(max_r0, std::fabs(nc_math::bf16_to_f32(got[i]) - ref));
                }
            }
            // mode=1: count=2 blocks of 4096 BF16 + 4096 BF16 -> RNE BF16
            std::vector<std::vector<uint16_t>> a_in(2u, std::vector<uint16_t>(4096u));
            std::vector<std::vector<uint16_t>> b_in(2u, std::vector<uint16_t>(4096u));
            for (uint32_t b = 0u; b < 2u; ++b) {
                for (uint32_t i = 0u; i < 4096u; ++i) {
                    a_in[b][i] = nc_math::f32_to_bf16(std::sin(float((b + 1u) * 19u + i * 5u)) * 0.8f);
                    b_in[b][i] = nc_math::f32_to_bf16(std::cos(float((b + 3u) * 11u + i * 7u)) * 0.6f);
                }
                sess.write_l1(0u, root, in_ring + b * 0x4000u + 0x0000u,
                              reinterpret_cast<const uint8_t *>(a_in[b].data()), 8192u);
                sess.write_l1(0u, root, in_ring + b * 0x4000u + 0x2000u,
                              reinterpret_cast<const uint8_t *>(b_in[b].data()), 8192u);
            }
            NcPfSpDesc dr1{};
            dr1.mode = 1u;
            dr1.count = 2u;
            dr1.src0_l1 = in_ring;
            dr1.out0_l1 = out_ring;
            dr1.w_ready = 2u;
            dr1.o_free = 4u;
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dr1), sizeof(dr1));
            exec_unit_op(44u);
            float max_r1 = 0.0f;
            for (uint32_t b = 0u; b < 2u; ++b) {
                std::vector<uint16_t> got(4096u);
                sess.read_l1(0u, root, out_ring + b * 0x2000u, reinterpret_cast<uint8_t *>(got.data()), 8192u);
                for (uint32_t i = 0u; i < 4096u; ++i) {
                    const float ref = nc_math::bf16_to_f32(
                        nc_math::f32_to_bf16(nc_math::bf16_to_f32(a_in[b][i]) + nc_math::bf16_to_f32(b_in[b][i])));
                    max_r1 = std::max(max_r1, std::fabs(nc_math::bf16_to_f32(got[i]) - ref));
                }
            }
            const bool okr = (max_r0 <= 3e-2f && max_r1 <= 2e-2f);
            unit_ok &= okr;
            std::printf("  [MOE_EXP_RED m0/m1] max0=%.4e max1=%.4e %s\n", max_r0, max_r1, okr ? "PASS" : "FAIL");
        }
        // Track A Wave 2: Verify lock-free NOC0 AT_INC_GET multi-core work-stealing (m_rows=45u)
        {
            constexpr uint32_t kTotal = 256u;
            NcPfSpDesc da{};
            da.p[0] = kTotal;
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&da), sizeof(da));
            exec_unit_op(45u);
            uint32_t final_ctr = sess.read_l1_u32(0u, root, NC_PF_SCRATCH_ADDR);
            std::vector<uint32_t> seen(kTotal * 4u, 0u);
            sess.read_l1(0u, root, NC_PF_SCRATCH_ADDR + 0x0100u, reinterpret_cast<uint8_t *>(seen.data()),
                         kTotal * 16u);
            uint32_t missing = 0u;
            for (uint32_t i = 0u; i < kTotal; ++i) {
                if (seen[i * 4u] == 0u) {
                    ++missing;
                }
            }
            const bool oka = (missing == 0u && final_ctr == kTotal + uint32_t(g.coords.size()));
            unit_ok &= oka;
            std::printf("  [NOC0 AT_INC_GET %zu cores x %u] ctr=%u missing=%u %s\n", g.coords.size(), kTotal, final_ctr,
                        missing, oka ? "PASS" : "FAIL");
        }
        // Track A Wave 2: Verify co-resident NCRISC (m_rows=46u: OP_Z_TRANSPOSE + OP_Y_SCATTER via NOC1!)
        {
            constexpr uint32_t kBs = 21u;
            constexpr uint32_t kRg = 3u; // 24 padded rows
            const uint32_t z_src_l1 = NC_PF_SCRATCH_ADDR + 0x00000u;  // 21 * 1536 = 32,256 B
            const uint32_t z_dst_l1 = NC_PF_SCRATCH_ADDR + 0x10000u;  // 3 * 48 * 256 = 36,864 B
            std::vector<uint16_t> z_rm(kBs * 768u);
            for (uint32_t j = 0u; j < kBs * 768u; ++j) {
                z_rm[j] = uint16_t(0x3C00u + (j % 4096u));
            }
            sess.write_l1(0u, root, z_src_l1, reinterpret_cast<const uint8_t *>(z_rm.data()), z_rm.size() * 2u);
            NcPfNcriscMb nmb{};
            nmb.src_l1 = z_src_l1;
            nmb.dst_l1 = z_dst_l1;
            nmb.bs = kBs;
            nmb.rg = kRg;
            nmb.z_ready = kBs;
            // Write fields after go/done/op (offset 12) so we don't clobber NCRISC's go/done handshake!
            sess.write_l1(0u, root, NC_PF_NCRISC_MB_ADDR + 12u, reinterpret_cast<const uint8_t *>(&nmb) + 12u,
                          sizeof(nmb) - 12u);
            NcPfSpDesc dnc{};
            dnc.p[0] = NC_PF_NC_OP_Z_TRANSPOSE;
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dnc), sizeof(dnc));
            exec_unit_op(46u);
            std::vector<uint16_t> z_got(kRg * 48u * 128u);
            sess.read_l1(0u, root, z_dst_l1, reinterpret_cast<uint8_t *>(z_got.data()), z_got.size() * 2u);
            uint32_t z_bad = 0u;
            for (uint32_t q = 0u; q < 12u; ++q) {
                for (uint32_t gi = 0u; gi < kRg; ++gi) {
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const uint32_t kt = q * 4u + sub;
                        for (uint32_t lr = 0u; lr < 8u; ++lr) {
                            const uint32_t j = gi * 8u + lr;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                const uint16_t exp = (j < kBs) ? z_rm[j * 768u + kt * 16u + c] : 0u;
                                const uint16_t got = z_got[((q * kRg + gi) * 4u + sub) * 128u + lr * 16u + c];
                                if (got != exp) {
                                    ++z_bad;
                                }
                            }
                        }
                    }
                }
            }
            // OP_Y_SCATTER: gather BF16 y_tiled [rg, 48, 8, 16] -> NOC1 DRAM ExpOut!
            const uint32_t y_src_l1 = z_dst_l1;
            const uint32_t y_stg_l1 = NC_PF_SCRATCH_ADDR + 0x20000u; // 4 * 1536 = 6144 B
            const uint32_t items_l1 = NC_PF_SCRATCH_ADDR + 0x24000u;
            const uint32_t exp_dram = 0x01300000u;
            std::vector<uint16_t> y_tiled(kRg * 48u * 128u);
            for (uint32_t gi = 0u; gi < kRg; ++gi) {
                for (uint32_t s = 0u; s < 48u; ++s) {
                    for (uint32_t lr = 0u; lr < 8u; ++lr) {
                        for (uint32_t oc = 0u; oc < 16u; ++oc) {
                            y_tiled[(gi * 48u + s) * 128u + lr * 16u + oc] =
                                uint16_t(0x4000u + (((gi * 8u + lr) * 768u + s * 16u + oc) % 4096u));
                        }
                    }
                }
            }
            struct TestRouteItem {
                uint32_t tok_ks;
                float weight;
            };
            std::vector<TestRouteItem> items(kBs);
            for (uint32_t j = 0u; j < kBs; ++j) {
                const uint32_t tok = j * 3u + 1u;
                const uint32_t ks = j % NC_TOP_K;
                items[j] = {tok | (ks << 16) | (0x55u << 24), 1.0f};
            }
            sess.write_l1(0u, root, y_src_l1, reinterpret_cast<const uint8_t *>(y_tiled.data()), y_tiled.size() * 2u);
            sess.write_l1(0u, root, items_l1, reinterpret_cast<const uint8_t *>(items.data()),
                          items.size() * sizeof(TestRouteItem));
            nmb.src_l1 = y_src_l1;
            nmb.dst_l1 = y_stg_l1;
            nmb.items_l1 = items_l1;
            nmb.exp_out_dram = exp_dram;
            nmb.bs = kBs;
            nmb.rg = kRg;
            nmb.vc = 0u;
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                nmb.dram_noc1[ch] = TtQb2Session::dram_noc1_coord(ch);
            }
            sess.write_l1(0u, root, NC_PF_NCRISC_MB_ADDR + 12u, reinterpret_cast<const uint8_t *>(&nmb) + 12u,
                          sizeof(nmb) - 12u);
            dnc.p[0] = NC_PF_NC_OP_Y_SCATTER;
            sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&dnc), sizeof(dnc));
            exec_unit_op(46u);
            uint32_t y_bad = 0u;
            for (uint32_t j = 0u; j < kBs; ++j) {
                const uint32_t tok = j * 3u + 1u;
                const uint32_t ks = j % NC_TOP_K;
                const uint32_t ch = tok & 7u;
                const uint32_t off = ((tok >> 3) * NC_TOP_K + ks) * 1536u;
                std::vector<uint16_t> got_row(768u);
                sess.read_dram(0u, ch, exp_dram + off, reinterpret_cast<uint8_t *>(got_row.data()), 1536u);
                for (uint32_t col = 0u; col < 768u; ++col) {
                    const uint16_t exp = uint16_t(0x4000u + ((j * 768u + col) % 4096u));
                    if (got_row[col] != exp) {
                        ++y_bad;
                    }
                }
            }
            const bool oknc = (z_bad == 0u && y_bad == 0u);
            unit_ok &= oknc;
            std::printf("  [NCRISC Z_TRANSPOSE + Y_SCATTER] z_bad=%u y_bad=%u %s\n", z_bad, y_bad,
                        oknc ? "PASS" : "FAIL");
        }
        // Track A Wave 2: Verify run_gemm64 dynamic step_faces (sf=8/12/16) + out_mode=0 (BF16 O_blk),
        // out_mode=2 (exact FP32 O_blk — runs on BOTH ttsim & silicon!), out_mode=4 (fused clamped_relu2 -> A_blk!)
        {
            const uint32_t dram_a = 0x01000000u;
            const uint32_t dram_w = 0x01100000u;
            const uint32_t dram_o = 0x01200000u;
            struct FoldCase {
                uint32_t mb;
                uint32_t nb;
                uint32_t kb;
                uint32_t out_mode;
            };
            std::vector<FoldCase> cases;
            if (use_sim) {
                // FP32 output (out_mode=2) uses PACR 0x001u (works on ttsim!); tests sf=8, sf=12, sf=16, sf=24!
                cases = {{4u, 2u, 2u, 2u}, {4u, 3u, 3u, 2u}, {4u, 2u, 4u, 2u}, {4u, 2u, 6u, 2u}};
            } else {
                cases = {
                    {64u, 3u, 2u, 0u}, {64u, 2u, 4u, 2u}, {64u, 3u, 3u, 0u},
                    {64u, 4u, 6u, 0u}, {33u, 3u, 4u, 4u}, {64u, 4u, 4u, 4u},
                };
            }
            for (const auto &fc_case : cases) {
                const uint32_t m_blocks = fc_case.mb;
                const uint32_t nb_case = fc_case.nb;
                const uint32_t k_blocks = fc_case.kb;
                const uint32_t sf = pf_gemm64_step_faces_host(k_blocks);
                const uint32_t k_steps = (k_blocks * 4u) / sf;
                const uint32_t w_blk_b = sf * 1088u;
                const uint32_t exp_blk_b = sf * 64u;
                const uint32_t M = m_blocks * 64u;
                const uint32_t N = nb_case * 64u;
                const uint32_t K = k_blocks * 64u;
                std::vector<uint16_t> A_rm(M * K);
                for (uint32_t r = 0u; r < M; ++r) {
                    for (uint32_t k = 0u; k < K; ++k) {
                        A_rm[r * K + k] = nc_math::f32_to_bf16(std::sin(float((r + 1u) * 7u + k * 5u)) * 0.6f);
                    }
                }
                for (uint32_t mb = 0u; mb < m_blocks; ++mb) {
                    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
                        std::vector<uint16_t> blk(4096u);
                        for (uint32_t f = 0u; f < 4u; ++f) {
                            for (uint32_t r = 0u; r < 64u; ++r) {
                                std::memcpy(&blk[(f * 64u + r) * 16u],
                                            &A_rm[(mb * 64u + r) * K + kb * 64u + f * 16u], 32u);
                            }
                        }
                        const uint32_t ch = mb & 7u;
                        const uint32_t slot = (mb >> 3) * k_blocks + kb;
                        sess.write_dram(0u, ch, dram_a + slot * 8192u, reinterpret_cast<const uint8_t *>(blk.data()),
                                        8192u);
                    }
                }
                std::vector<float> W_deq(N * K, 0.0f);
                const uint32_t k_tiles = K >> 4;
                const uint32_t strip_b = k_tiles * 272u;
                for (uint32_t nb = 0u; nb < nb_case; ++nb) {
                    std::vector<uint8_t> sp[4];
                    for (uint32_t fc = 0u; fc < 4u; ++fc) {
                        std::vector<float> rows(16u * K);
                        for (uint32_t oc = 0u; oc < 16u; ++oc) {
                            for (uint32_t k = 0u; k < K; ++k) {
                                rows[oc * K + k] =
                                    std::cos(float((nb * 64u + fc * 16u + oc + 1u) * 13u + k * 3u)) * 0.5f;
                            }
                        }
                        sp[fc].resize(strip_b);
                        nc::pack_bfp8_strip_chunked(rows.data(), K, sp[fc].data());
                        for (uint32_t oc = 0u; oc < 16u; ++oc) {
                            nc::unpack_bfp8_strip_row(sp[fc].data(), K, oc,
                                                      W_deq.data() + (nb * 64u + fc * 16u + oc) * K);
                        }
                    }
                    std::vector<uint8_t> row_blks(k_steps * w_blk_b, 0u);
                    for (uint32_t ks = 0u; ks < k_steps; ++ks) {
                        uint8_t *blk = row_blks.data() + ks * w_blk_b;
                        for (uint32_t f = 0u; f < sf; ++f) {
                            const uint32_t kt = ks * sf + f;
                            const uint32_t e_off = kt * 16u;
                            const uint32_t d_off = k_tiles * 16u + kt * 256u;
                            for (uint32_t fc = 0u; fc < 4u; ++fc) {
                                const uint32_t z = f * 4u + fc;
                                std::memcpy(blk + z * 16u, sp[fc].data() + e_off, 16u);
                                std::memcpy(blk + exp_blk_b + z * 256u, sp[fc].data() + d_off, 256u);
                            }
                        }
                    }
                    sess.write_dram(0u, nb & 7u, dram_w + (nb >> 3) * k_steps * w_blk_b, row_blks.data(),
                                    row_blks.size());
                }

                NcPfSpDesc d{};
                d.u_l1[0] = dram_a;
                d.u_l1[1] = dram_w;
                d.u_l1[2] = dram_o;
                d.p[0] = m_blocks;
                d.p[1] = nb_case;
                d.p[2] = k_blocks;
                d.p[3] = NC_WFMT_BFP8;
                d.p[4] = fc_case.out_mode;
                sess.write_l1(0u, root, NC_PF_OP_ADDR, reinterpret_cast<const uint8_t *>(&d), sizeof(d));
                exec_unit_op(43u);

                float max_e = 0.0f;
                const bool is_f32 = (fc_case.out_mode & 2u) != 0u;
                const bool is_relu2 = (fc_case.out_mode & 4u) != 0u;
                for (uint32_t gm = 0u; gm < m_blocks; ++gm) {
                    for (uint32_t gn = 0u; gn < nb_case; ++gn) {
                        uint32_t ch = 0u;
                        uint32_t slot = 0u;
                        if (is_relu2) {
                            ch = gm & 7u;
                            slot = (gm >> 3) * nb_case + gn;
                        } else {
                            const uint32_t out_idx = gm * nb_case + gn;
                            ch = out_idx & 7u;
                            slot = out_idx >> 3;
                        }
                        std::vector<float> ob_f32(is_f32 ? 4096u : 0u);
                        std::vector<uint16_t> ob_bf16(is_f32 ? 0u : 4096u);
                        if (is_f32) {
                            sess.read_dram(0u, ch, dram_o + slot * 16384u,
                                           reinterpret_cast<uint8_t *>(ob_f32.data()), 16384u);
                        } else {
                            sess.read_dram(0u, ch, dram_o + slot * 8192u,
                                           reinterpret_cast<uint8_t *>(ob_bf16.data()), 8192u);
                        }
                        for (uint32_t f = 0u; f < 4u; ++f) {
                            for (uint32_t r = 0u; r < 64u; ++r) {
                                for (uint32_t oc = 0u; oc < 16u; ++oc) {
                                    double acc = 0.0;
                                    const uint32_t gr = gm * 64u + r;
                                    const uint32_t gc = gn * 64u + f * 16u + oc;
                                    for (uint32_t k = 0u; k < K; ++k) {
                                        acc += double(nc_math::bf16_to_f32(A_rm[gr * K + k])) *
                                               double(W_deq[gc * K + k]);
                                    }
                                    float ref = float(acc);
                                    if (is_relu2) {
                                        ref = nc_math::clamped_relu2(nc_math::bf16_to_f32(nc_math::f32_to_bf16(ref)));
                                    }
                                    const uint32_t idx = (f * 64u + r) * 16u + oc;
                                    const float gv = is_f32 ? ob_f32[idx] : nc_math::bf16_to_f32(ob_bf16[idx]);
                                    max_e = std::max(max_e, std::fabs(gv - ref));
                                }
                            }
                        }
                    }
                }
                const float tol = is_relu2 ? 0.35f : 0.08f;
                const bool okg = (max_e < tol);
                unit_ok &= okg;
                std::printf("  [GEMM64 mb=%u nb=%u kb=%u sf=%u om=%u] max|d|=%.4e %s\n", m_blocks, nb_case, k_blocks, sf,
                            fc_case.out_mode, max_e, okg ? "PASS" : "FAIL");
            }
        }
        std::printf("[unit-vec] OVERALL: %s\n", unit_ok ? "ALL PASS" : "FAIL");
        unit_all_ok = unit_all_ok && unit_ok;
        }

        NcDecCmd stop{};
        stop.go = ++cmd_seq;
        stop.op = NC_OP_STOP;
        sess.write_l1(0u, root, NC_DEC_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&stop) + 4u, sizeof(stop) - 4u);
        sess.write_l1_u32(0u, root, NC_DEC_CMD_ADDR, cmd_seq);
        wait_done(cmd_seq);
        return unit_all_ok ? 0 : 1;
    }
    if (ttq_path.empty()) {
        std::fprintf(stderr, "nc-verify-prefill requires --ttq <model.ttq>\n");
        return 2;
    }
    if (skip_goldens) {
        goldens.clear();
    } else if (goldens.empty() && bench_prefill_len == 0u && !bench_128k && bench_seq_len == 0u && soak_sec == 0u &&
               !run_sp_sweep) {
        std::fprintf(stderr, "nc-verify-prefill requires --golden <golden.npz> (or --no-goldens with a bench flag)\n");
        return 2;
    }

    NcRuntime rt;
    rt.load_and_boot(ttq_path, TtFirmwareBackend::silicon, nullptr, true, max_blocks);

    // 0. Measure live nc_tramp Decode <-> Prefill round-trip latency (5 iterations, ZERO host BRISC/ERISC resets!)
    {
        std::vector<double> d2p_us, p2d_us, d2p_pure, p2d_pure;
        for (int it = 0; it < 5; ++it) {
            d2p_us.push_back(rt.switch_overlay(NcActiveOverlay::Prefill));
            d2p_pure.push_back(rt.last_pure_tramp_us());
            p2d_us.push_back(rt.switch_overlay(NcActiveOverlay::Decode));
            p2d_pure.push_back(rt.last_pure_tramp_us());
        }
        std::sort(d2p_us.begin(), d2p_us.end());
        std::sort(p2d_us.begin(), p2d_us.end());
        std::sort(d2p_pure.begin(), d2p_pure.end());
        std::sort(p2d_pure.begin(), p2d_pure.end());
        std::printf("\n=== Live nc_tramp Overlay Switching (4x%zu=%zu cores, ZERO host BRISC/ERISC resets) ===\n",
                    rt.session().grid(0).coords.size(), 4u * rt.session().grid(0).coords.size());
        std::printf("  Pure nc_tramp (park+reload+boot): D->P median %.1f us (min %.1f us) | P->D median %.1f us (min %.1f us)\n",
                    d2p_pure[2], d2p_pure[0], p2d_pure[2], p2d_pure[0]);
        std::printf("  Total (+ SMC DVFS %u<->1350 MHz): D->P median %.1f us (min %.1f us) | P->D median %.1f us (min %.1f us)\n",
                    rt.prefill_fmax_mhz(), d2p_us[2], d2p_us[0], p2d_us[2], p2d_us[0]);
    }

    auto read_ids = [](const NpyArray &arr) -> std::vector<uint32_t> {
        const size_t n = arr.numel();
        std::vector<uint32_t> out(n);
        if (arr.dtype.find("i8") != std::string::npos) {
            for (size_t i = 0; i < n; ++i) {
                out[i] = uint32_t(arr.as_i64()[i]);
            }
        } else {
            for (size_t i = 0; i < n; ++i) {
                out[i] = uint32_t(arr.as_i32()[i]);
            }
        }
        return out;
    };

    bool all_pass = true;
    constexpr size_t kSnapElems = size_t(NC_STREAMS) * kDim;

    for (const std::string &gpath : goldens) {
        const auto npz = load_npz(gpath);
        const auto prompt_ids = read_ids(npz.at("prompt_ids"));
        const auto gen_ids = read_ids(npz.at("gen_ids"));
        const auto &pf_snaps_arr = npz.at("prefill_block_snaps");
        const auto &pf_logits_arr = npz.at("prefill_logits");
        const auto &dec_logits_arr = npz.at("decode_logits");
        const size_t P = prompt_ids.size();
        const size_t D = gen_ids.size();

        std::printf("\n================================================================================\n");
        std::printf("[nc-verify-prefill] Golden: %s (P=%zu, D=%zu, chunk=%u)\n", gpath.c_str(), P, D, chunk_size);
        std::printf("================================================================================\n");

        // 1. Prefill prompt via overlay_prefill -> live nc_tramp -> 4-step overlay_decode vs PyTorch golden
        rt.reset_slot(0u);
        std::vector<float> pf_logits, pf_snaps;
        NcStepTiming pf_timing{};
        rt.prefill_prompt(prompt_ids, 0u, 0u, chunk_size, true, max_blocks, true, &pf_logits, &pf_snaps, &pf_timing);

        const float *ref_snaps = pf_snaps_arr.as_f32();
        double min_snap_cos = 1.0, max_snap_rel = 0.0;
        for (uint32_t bi = 0u; bi <= max_blocks; ++bi) {
            const VecMetrics vm =
                compare_f32(ref_snaps + size_t(bi) * kSnapElems, pf_snaps.data() + size_t(bi) * kSnapElems, kSnapElems);
            min_snap_cos = std::min(min_snap_cos, vm.cos_sim);
            max_snap_rel = std::max(max_snap_rel, vm.rel_rms);
            if (bi == 0u || bi == 10u || bi == 20u || bi == 30u || bi == max_blocks || !(vm.cos_sim >= 0.995)) {
                std::printf("  snap[%2u]: cos=%.6f  rel=%.5f  max_abs=%.4e\n", bi, vm.cos_sim, vm.rel_rms, vm.max_abs);
            }
        }
        const VecMetrics last_snap =
            compare_f32(ref_snaps + size_t(max_blocks) * kSnapElems, pf_snaps.data() + size_t(max_blocks) * kSnapElems,
                        kSnapElems);

        const LogitMetrics lm = compare_logits(pf_logits_arr.as_f32(), pf_logits.data(), kVocabSize);
        const double pf_ms = pf_timing.host_us / 1e3;
        const double mhz_ms = double(pf_timing.aiclk_mhz) * 1e3;
        std::printf("  Prefill logits (P=%zu @ %u MHz, %.2f ms, %.1f tok/s | mix=%.2f ffn=%.2f lmh=%.2f nrm=%.2f eth=%.2f ms):\n",
                    P, pf_timing.aiclk_mhz, pf_ms, (1000.0 * double(P)) / pf_ms,
                    double(pf_timing.stage_cycles[0]) / mhz_ms, double(pf_timing.stage_cycles[1]) / mhz_ms,
                    double(pf_timing.stage_cycles[2]) / mhz_ms, double(pf_timing.stage_cycles[3]) / mhz_ms,
                    double(pf_timing.eth_cycles) / mhz_ms);
        std::printf("    cos=%.6f  rel=%.5f  D_KL=%.6f  top1_ref=%u top1_dev=%u  top5_overlap=%u/5\n", lm.vec.cos_sim,
                    lm.vec.rel_rms, lm.kl_ref_dev, lm.top1_ref, lm.top1_dev, lm.top5_overlap);

        // Live switch to overlay_decode & generate greedy continuation!
        const double sw_us = rt.switch_overlay(NcActiveOverlay::Decode);
        const uint32_t steps = uint32_t(std::min<size_t>(decode_steps, D));
        uint32_t cur_tok = lm.top1_dev;
        uint32_t tok_matches = (cur_tok == gen_ids[0]) ? 1u : 0u;
        std::printf("  Live nc_tramp Prefill->Decode: %.1f us | step 0: ref=%u dev=%u (%s)\n", sw_us, gen_ids[0],
                    cur_tok, (cur_tok == gen_ids[0]) ? "MATCH" : "DIFF");
        for (uint32_t s = 1u; s < steps; ++s) {
            std::vector<float> dlog;
            NcDecodeArgs da{};
            da.token_ids = {cur_tok};
            da.pos_ids = {uint32_t(P + s - 1u)};
            da.slot_ids = {0u};
            da.commit = true;
            da.run_lm_head = true;
            da.max_blocks = max_blocks;
            rt.decode_step(da, &dlog, nullptr, nullptr);
            const LogitMetrics dlm =
                compare_logits(dec_logits_arr.as_f32() + size_t(s - 1u) * kVocabSize, dlog.data(), kVocabSize);
            if (dlm.top1_dev == gen_ids[s]) {
                ++tok_matches;
            }
            std::printf("    decode step %u (pos=%zu): cos=%.6f  D_KL=%.6f  ref=%u dev=%u (%s)\n", s, P + s - 1u,
                        dlm.vec.cos_sim, dlm.kl_ref_dev, gen_ids[s], dlm.top1_dev,
                        (dlm.top1_dev == gen_ids[s]) ? "MATCH" : "DIFF");
            cur_tok = dlm.top1_dev;
        }

        const bool golden_ok = (last_snap.cos_sim >= 0.990) && (min_snap_cos >= 0.980) && (lm.vec.cos_sim >= 0.990) &&
                               (lm.kl_ref_dev < 0.01) && (lm.top5_overlap >= 4u) && (tok_matches == steps);
        std::printf("  [Gate: Golden Prefill->Decode] %s (snap[40]=%.6f, min_snap=%.6f, logits=%.6f, D_KL=%.6f, greedy=%u/%u)\n",
                    golden_ok ? "PASS" : "FAIL", last_snap.cos_sim, min_snap_cos, lm.vec.cos_sim, lm.kl_ref_dev,
                    tok_matches, steps);
        all_pass = all_pass && golden_ok;

        // 2. Hard Law #6 Cross-Overlay Parity (overlay_prefill vs overlay_decode on exact same prompt!)
        if (run_cross_overlay && P <= 128u) {
            std::printf("\n  --- Hard Law #6 Cross-Overlay Parity (overlay_prefill vs overlay_decode, P=%zu) ---\n", P);
            // Capture prefill states on slot 0 cleanly (before decode steps mutated slot 0!)
            rt.reset_slot(0u);
            std::vector<float> pf_log2, pf_sn2;
            rt.prefill_prompt(prompt_ids, 0u, 0u, chunk_size, true, max_blocks, true, &pf_log2, &pf_sn2, nullptr);

            std::vector<std::vector<float>> pf_ssm(32u);
            std::vector<std::vector<uint16_t>> pf_conv(32u);
            for (uint32_t g = 0u; g < 32u; ++g) {
                rt.read_gdp_state(g, 0u, pf_ssm[g], pf_conv[g]);
            }
            const uint32_t n_full_blks = uint32_t(P >> 4);
            std::vector<std::vector<uint8_t>> pf_tail(8u), pf_page0(8u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                rt.read_dsa_tail(d, 0u, pf_tail[d]);
                if (n_full_blks > 0u) {
                    rt.read_dsa_page(d, 0u, pf_page0[d]);
                }
            }

            // Now run exact same P tokens step-by-step through overlay_decode on slot 0!
            rt.reset_slot(0u);
            std::vector<float> dec_log, dec_sn;
            for (size_t p = 0; p < P; ++p) {
                const bool last = (p + 1u == P);
                NcDecodeArgs da{};
                da.token_ids = {prompt_ids[p]};
                da.pos_ids = {uint32_t(p)};
                da.slot_ids = {0u};
                da.commit = true;
                da.run_lm_head = last;
                da.max_blocks = max_blocks;
                da.dump_snaps = last;
                rt.decode_step(da, last ? &dec_log : nullptr, last ? &dec_sn : nullptr, nullptr);
            }

            const VecMetrics x_snap = compare_f32(dec_sn.data() + size_t(max_blocks) * kSnapElems,
                                                  pf_sn2.data() + size_t(max_blocks) * kSnapElems, kSnapElems);
            const LogitMetrics x_log = compare_logits(dec_log.data(), pf_log2.data(), kVocabSize);

            double max_ssm_rel = 0.0, min_ssm_cos = 1.0;
            double max_conv_rel = 0.0, min_conv_cos = 1.0;
            for (uint32_t g = 0u; g < 32u; ++g) {
                std::vector<float> ds;
                std::vector<uint16_t> dc;
                rt.read_gdp_state(g, 0u, ds, dc);
                const VecMetrics sm = compare_f32(ds.data(), pf_ssm[g].data(), ds.size());
                max_ssm_rel = std::max(max_ssm_rel, sm.rel_rms);
                min_ssm_cos = std::min(min_ssm_cos, sm.cos_sim);
                std::vector<float> dcf(dc.size()), pcf(pf_conv[g].size());
                for (size_t i = 0; i < dc.size(); ++i) {
                    uint32_t db = uint32_t(dc[i]) << 16;
                    uint32_t pb = uint32_t(pf_conv[g][i]) << 16;
                    std::memcpy(&dcf[i], &db, 4);
                    std::memcpy(&pcf[i], &pb, 4);
                }
                const VecMetrics cm = compare_f32(dcf.data(), pcf.data(), dcf.size());
                max_conv_rel = std::max(max_conv_rel, cm.rel_rms);
                min_conv_cos = std::min(min_conv_cos, cm.cos_sim);
            }

            double max_kv_rel = 0.0, min_kv_cos = 1.0, worst_kv_blk_rel = 0.0;
            double max_tail_rel = 0.0, min_tail_cos = 1.0;
            const uint32_t rem_tail = uint32_t(P & 15u);
            for (uint32_t d = 0u; d < 8u; ++d) {
                if (n_full_blks > 0u) {
                    std::vector<uint8_t> dpage;
                    rt.read_dsa_page(d, 0u, dpage);
                    const uint32_t nb = std::min(n_full_blks, 16u);
                    std::vector<float> df, pf, d_all, p_all;
                    d_all.reserve(size_t(nb) * 10240u);
                    p_all.reserve(size_t(nb) * 10240u);
                    for (uint32_t b = 0u; b < nb; ++b) {
                        unpack_dsa_blk_f32(dpage.data() + size_t(b) * NC_DSA_BLK_BYTES, df);
                        unpack_dsa_blk_f32(pf_page0[d].data() + size_t(b) * NC_DSA_BLK_BYTES, pf);
                        const VecMetrics km = compare_f32(df.data(), pf.data(), df.size());
                        if (km.rel_rms >= 0.08) {
                            const VecMetrics km_k = compare_f32(df.data(), pf.data(), 4096u);
                            const VecMetrics km_v = compare_f32(df.data() + 4096u, pf.data() + 4096u, 4096u);
                            const VecMetrics km_i = compare_f32(df.data() + 8192u, pf.data() + 8192u, 2048u);
                            std::printf("      [DSA KV diff] dsa_l=%u blk=%u tot=%.5f (K=%.5f V=%.5f Kidx=%.5f)\n",
                                        d, b, km.rel_rms, km_k.rel_rms, km_v.rel_rms, km_i.rel_rms);
                        }
                        worst_kv_blk_rel = std::max(worst_kv_blk_rel, km.rel_rms);
                        d_all.insert(d_all.end(), df.begin(), df.end());
                        p_all.insert(p_all.end(), pf.begin(), pf.end());
                    }
                    const VecMetrics lay_km = compare_f32(d_all.data(), p_all.data(), d_all.size());
                    max_kv_rel = std::max(max_kv_rel, lay_km.rel_rms);
                    min_kv_cos = std::min(min_kv_cos, lay_km.cos_sim);
                }
                if (rem_tail > 0u) {
                    std::vector<uint8_t> dtail;
                    rt.read_dsa_tail(d, 0u, dtail);
                    auto cmp_tail_slice = [&](size_t byte_off, size_t dim) {
                        const size_t n_el = size_t(rem_tail) * dim;
                        std::vector<float> a(n_el), b(n_el);
                        const auto *da_p = reinterpret_cast<const uint16_t *>(dtail.data() + byte_off);
                        const auto *pa_p = reinterpret_cast<const uint16_t *>(pf_tail[d].data() + byte_off);
                        for (size_t i = 0; i < n_el; ++i) {
                            uint32_t u1 = uint32_t(da_p[i]) << 16, u2 = uint32_t(pa_p[i]) << 16;
                            std::memcpy(&a[i], &u1, 4);
                            std::memcpy(&b[i], &u2, 4);
                        }
                        const VecMetrics tm = compare_f32(a.data(), b.data(), n_el);
                        max_tail_rel = std::max(max_tail_rel, tm.rel_rms);
                        min_tail_cos = std::min(min_tail_cos, tm.cos_sim);
                    };
                    cmp_tail_slice(0u, 256u);
                    cmp_tail_slice(8192u, 256u);
                    cmp_tail_slice(16384u, 128u);
                }
            }

            const bool x_ok = (x_snap.rel_rms < 0.08) && (x_log.vec.rel_rms < 0.08) && (max_ssm_rel < 0.08) &&
                              (max_conv_rel < 0.08) && (max_kv_rel < 0.08) && (min_kv_cos >= 0.990) &&
                              (max_tail_rel < 0.08);
            std::printf("    hidden[40]: rel=%.5f cos=%.6f | logits: rel=%.5f cos=%.6f D_KL=%.6f\n", x_snap.rel_rms,
                        x_snap.cos_sim, x_log.vec.rel_rms, x_log.vec.cos_sim, x_log.kl_ref_dev);
            std::printf("    GDP 32L SSM: max_rel=%.5f min_cos=%.6f | conv1d: max_rel=%.5f min_cos=%.6f\n", max_ssm_rel,
                        min_ssm_cos, max_conv_rel, min_conv_cos);
            std::printf(
                "    DSA 8L BFP8 KV+Idx (%u blks): max_rel=%.5f min_cos=%.6f (worst_blk=%.5f) | DsaTail (%u tok): max_rel=%.5f min_cos=%.6f\n",
                n_full_blks, max_kv_rel, min_kv_cos, worst_kv_blk_rel, rem_tail, max_tail_rel, min_tail_cos);
            std::printf("  [Gate: Hard Law #6 Cross-Overlay Parity (rel < 0.08)] %s\n", x_ok ? "PASS" : "FAIL");
            all_pass = all_pass && x_ok;

            // 3. Chunk-Boundary Invariance Test (non-16-aligned chunk=19 vs full-prompt single chunk!)
            if (run_chunk_boundary && P >= 32u) {
                const uint32_t split_c = 19u;
                rt.reset_slot(0u);
                std::vector<float> cb_log, cb_sn;
                rt.prefill_prompt(prompt_ids, 0u, 0u, split_c, true, max_blocks, true, &cb_log, &cb_sn, nullptr);
                const VecMetrics cb_h = compare_f32(pf_sn2.data() + size_t(max_blocks) * kSnapElems,
                                                    cb_sn.data() + size_t(max_blocks) * kSnapElems, kSnapElems);
                const LogitMetrics cb_l = compare_logits(pf_log2.data(), cb_log.data(), kVocabSize);
                double cb_ssm_rel = 0.0;
                for (uint32_t g = 0u; g < 32u; ++g) {
                    std::vector<float> cs;
                    std::vector<uint16_t> cc;
                    rt.read_gdp_state(g, 0u, cs, cc);
                    cb_ssm_rel = std::max(cb_ssm_rel, compare_f32(pf_ssm[g].data(), cs.data(), cs.size()).rel_rms);
                }
                const bool cb_ok = (cb_h.rel_rms < 0.02) && (cb_l.vec.rel_rms < 0.02) && (cb_ssm_rel < 0.02) &&
                                   (cb_l.top1_ref == cb_l.top1_dev);
                std::printf("  [Gate: Chunk-Boundary Invariance (chunk=%u vs %u)] %s (snap_rel=%.5f, logits_rel=%.5f, D_KL=%.6f, ssm_rel=%.5f)\n",
                            split_c, chunk_size, cb_ok ? "PASS" : "FAIL", cb_h.rel_rms, cb_l.vec.rel_rms,
                            cb_l.kl_ref_dev, cb_ssm_rel);
                all_pass = all_pass && cb_ok;
            }
        }
        // --- S5B_V2_PREFILL ---
        if (compare_chunk > 0u && compare_chunk != chunk_size) {
            // Capture baseline chunk_size SSM states cleanly
            rt.reset_slot(0u);
            std::vector<float> base_log, base_sn;
            rt.prefill_prompt(prompt_ids, 0u, 0u, chunk_size, true, max_blocks, true, &base_log, &base_sn, nullptr);
            std::vector<std::vector<float>> base_ssm(32u);
            std::vector<std::vector<uint16_t>> base_conv(32u);
            for (uint32_t g = 0u; g < 32u; ++g) {
                rt.read_gdp_state(g, 0u, base_ssm[g], base_conv[g]);
            }

            rt.reset_slot(0u);
            std::vector<float> cc_log, cc_sn;
            rt.prefill_prompt(prompt_ids, 0u, 0u, compare_chunk, true, max_blocks, true, &cc_log, &cc_sn, nullptr);
            for (uint32_t bi = 0u; bi <= max_blocks; ++bi) {
                const VecMetrics vm = compare_f32(base_sn.data() + size_t(bi) * kSnapElems,
                                                  cc_sn.data() + size_t(bi) * kSnapElems, kSnapElems);
                if (bi == 0u || bi == 1u || bi == 2u || bi == 5u || bi == 10u || bi == 20u || bi == max_blocks ||
                    vm.rel_rms >= 0.01) {
                    std::printf("    cmp snap[%2u]: rel=%.5f cos=%.6f max_abs=%.4e\n", bi, vm.rel_rms, vm.cos_sim,
                                vm.max_abs);
                }
            }
            const VecMetrics cc_h = compare_f32(base_sn.data() + size_t(max_blocks) * kSnapElems,
                                                cc_sn.data() + size_t(max_blocks) * kSnapElems, kSnapElems);
            const LogitMetrics cc_l = compare_logits(base_log.data(), cc_log.data(), kVocabSize);
            double cc_ssm_rel = 0.0;
            for (uint32_t g = 0u; g < 32u; ++g) {
                std::vector<float> cs;
                std::vector<uint16_t> cc;
                rt.read_gdp_state(g, 0u, cs, cc);
                cc_ssm_rel = std::max(cc_ssm_rel, compare_f32(base_ssm[g].data(), cs.data(), cs.size()).rel_rms);
            }
            const bool cc_ok = (cc_h.rel_rms < 0.02) && (cc_l.vec.rel_rms < 0.02) && (cc_ssm_rel < 0.02) &&
                               (cc_l.top1_ref == cc_l.top1_dev);
            std::printf("  [Gate: Chunk-Boundary Invariance (chunk=%u vs %u)] %s (snap_rel=%.5f, logits_rel=%.5f, D_KL=%.6f, ssm_rel=%.5f)\n",
                        compare_chunk, chunk_size, cc_ok ? "PASS" : "FAIL", cc_h.rel_rms, cc_l.vec.rel_rms,
                        cc_l.kl_ref_dev, cc_ssm_rel);
            all_pass = all_pass && cc_ok;
        }
        // --- /S5B_V2_PREFILL ---
    }

    auto load_jsonl_prompt = [](const std::string &path, size_t min_len) -> std::vector<uint32_t> {
        std::ifstream ifs(path);
        if (!ifs) {
            throw std::runtime_error("Failed to open real Tekken prompt JSONL: " + path);
        }
        std::vector<uint32_t> best;
        std::string line;
        while (std::getline(ifs, line)) {
            if (line.empty()) {
                continue;
            }
            yyjson_doc *doc = yyjson_read(line.data(), line.size(), 0);
            if (!doc) {
                continue;
            }
            yyjson_val *root = yyjson_doc_get_root(doc);
            yyjson_val *arr = yyjson_obj_get(root, "prompt_ids");
            if (!arr) {
                arr = yyjson_obj_get(root, "input_ids");
            }
            if (arr && yyjson_is_arr(arr)) {
                std::vector<uint32_t> ids;
                ids.reserve(yyjson_arr_size(arr));
                size_t idx = 0u, max = 0u;
                yyjson_val *val = nullptr;
                yyjson_arr_foreach(arr, idx, max, val) {
                    ids.push_back(uint32_t(yyjson_get_uint(val)));
                }
                if (ids.size() >= min_len) {
                    yyjson_doc_free(doc);
                    return ids;
                }
                if (ids.size() > best.size()) {
                    best = std::move(ids);
                }
            }
            yyjson_doc_free(doc);
        }
        if (best.empty()) {
            throw std::runtime_error("No prompt_ids found in JSONL: " + path);
        }
        return best;
    };

    auto verify_prefill_fmax = [&]() -> bool {
        rt.switch_overlay(NcActiveOverlay::Prefill);
        const uint32_t want_mhz = rt.prefill_fmax_mhz();
        uint32_t clks[4]{};
        bool ok = true;
        for (size_t r = 0u; r < rt.session().num_chips(); ++r) {
            clks[r] = rt.session().live_aiclk_mhz(r);
            if (rt.session().is_silicon() && (clks[r] < want_mhz - 15u || clks[r] > want_mhz + 15u)) {
                ok = false;
            }
        }
        std::printf("  [HL7 Clock Check] live_aiclk_mhz(0..3) = [%u, %u, %u, %u] MHz (cap=%u MHz) -> %s\n", clks[0],
                    clks[1], clks[2], clks[3], want_mhz, ok ? "PASS" : "FAIL");
        return ok;
    };

    auto print_pf_profile = [&](double chunks, double mhz_ms, const char *tag) {
        if (std::getenv("NC_PROFILE") == nullptr) {
            return;
        }
        uint64_t p[NC_PROF_SLOTS]{};
        auto &s = const_cast<TtQb2Session &>(rt.session());
        s.read_l1(0u, s.grid(0u).coords[0], NC_PROF_ADDR, reinterpret_cast<uint8_t *>(p), sizeof(p));
        auto ms = [&](uint32_t i) { return double(p[i]) * chunks / mhz_ms; };
        std::printf("  [PROF %s x%.0f] gdp(gemm=%.1f db+cv+qk=%.1f ssm=%.1f onrm=%.1f ar=%.1f) dsa=%.1f "
                    "moe(pre=%.1f sh=%.1f exp=%.1f red+ar+nrm=%.1f up+ar=%.1f) dense=%.1f wr=%.1f ww=%.1f "
                    "| cum(layout=%.1f coll=%.1f)\n"
                    "  [PROF %s DSA+GATE x%.0f] dsa(s12=%.1f s34=%.1f s5=%.1f w1_idx=%.1f w1_rad=%.1f w1_tot=%.1f w2=%.1f) "
                    "moe_gate=%.1f\n"
                    // --- S5B_V2_PREFILL ---
                    "  [PROF %s MOE_EXP] w1=%.1f w2_rd=%.1f steal_z=%.1f w2_wt=%.1f nc_wt=%.1f sync=%.1f | jobs=%.0f/L r0=%.1f/L\n",
                    // --- /S5B_V2_PREFILL ---
                    tag, chunks, ms(0), ms(1), ms(2), ms(3), ms(4), ms(5), ms(6), ms(7), ms(8), ms(9), ms(10), ms(11),
                    ms(12), ms(13), ms(14), ms(15), tag, chunks, ms(16), ms(17), ms(18), ms(19), ms(20), ms(21), ms(22),
                    ms(23), tag, ms(24), ms(25), ms(26), ms(27), ms(28), ms(29), double(p[30]) / 28.0,
                    double(p[31]) / 28.0);
    };

    // 3b. Stage 8B-4 Single-Boot SP=4 vs Non-SP Parity & Invariance Sweep (C in {256,512,768,1024,1536,2048,3840,4096})
    if (run_sp_sweep) {
        rt.configure_page_table_for_batch(1u);
        std::vector<uint32_t> real_ids;
        try {
            real_ids = load_jsonl_prompt(prompt_jsonl, 4096u);
        } catch (...) {
        }
        if (real_ids.size() < 4096u) {
            real_ids.resize(4096u);
            for (uint32_t i = 0u; i < 4096u; ++i) {
                real_ids[i] = 1000u + ((i * 7919u + 13u) % 60000u);
            }
        }
        auto run_sp_check = [&](const char *tag, const std::vector<uint32_t> &toks,
                                const std::vector<uint32_t> &sp_chunks, uint32_t ref_chunk) {
            rt.reset_slot(0u);
            std::vector<float> ref_log, ref_sn;
            NcStepTiming ref_tm{};
            rt.prefill_prompt(toks, 0u, 0u, ref_chunk, true, max_blocks, true, &ref_log, &ref_sn, &ref_tm);
            std::vector<std::vector<float>> ref_ssm(32u);
            std::vector<std::vector<uint16_t>> ref_conv(32u);
            for (uint32_t g = 0u; g < 32u; ++g) {
                rt.read_gdp_state(g, 0u, ref_ssm[g], ref_conv[g]);
            }
            std::printf("\n=== [SP-Sweep] %s (P=%zu, ref non-SP chunk=%u: %.2f ms, %.1f tok/s) ===\n", tag,
                        toks.size(), ref_chunk, ref_tm.host_us / 1e3,
                        (1e6 * double(toks.size())) / std::max(ref_tm.host_us, 1.0));
            for (uint32_t sc : sp_chunks) {
                rt.reset_slot(0u);
                std::vector<float> sp_log, sp_sn;
                NcStepTiming sp_tm{};
                rt.prefill_prompt(toks, 0u, 0u, sc, true, max_blocks, true, &sp_log, &sp_sn, &sp_tm);
                const VecMetrics h_m = compare_f32(ref_sn.data() + size_t(max_blocks) * kSnapElems,
                                                   sp_sn.data() + size_t(max_blocks) * kSnapElems, kSnapElems);
                const LogitMetrics l_m = compare_logits(ref_log.data(), sp_log.data(), kVocabSize);
                double ssm_rel = 0.0;
                for (uint32_t g = 0u; g < 32u; ++g) {
                    std::vector<float> cs;
                    std::vector<uint16_t> cc;
                    rt.read_gdp_state(g, 0u, cs, cc);
                    ssm_rel = std::max(ssm_rel, compare_f32(ref_ssm[g].data(), cs.data(), cs.size()).rel_rms);
                }
                const bool ok =
                    (h_m.rel_rms < 1e-4) && (l_m.vec.rel_rms < 1e-4) && (ssm_rel < 1e-4) && (l_m.top1_ref == l_m.top1_dev);
                std::printf("  C=%4u SP vs %u non-SP: %s | %.2f ms (%.1f tok/s) | snap_rel=%.5f logits_rel=%.5f D_KL=%.6f ssm_rel=%.5f top1=%u/%u\n",
                            sc, ref_chunk, ok ? "PASS" : "FAIL", sp_tm.host_us / 1e3,
                            (1e6 * double(toks.size())) / std::max(sp_tm.host_us, 1.0), h_m.rel_rms, l_m.vec.rel_rms,
                            l_m.kl_ref_dev, ssm_rel, l_m.top1_ref, l_m.top1_dev);
                std::fflush(stdout);
                all_pass = all_pass && ok;
            }
        };
        if (run_sp_sweep) {
            std::vector<uint32_t> g_ids(real_ids.begin(), real_ids.begin() + 2112);
            run_sp_check("mixed_2112", g_ids, {256u, 512u, 768u, 1024u, 1536u, 2048u}, 320u);
        }
        for (uint32_t exact_c : {256u, 512u, 768u, 1024u, 1536u, 2048u, 3840u, 4096u}) {
            std::vector<uint32_t> p(real_ids.begin(), real_ids.begin() + exact_c);
            char tag[32];
            std::snprintf(tag, sizeof(tag), "exact_%u", exact_c);
            run_sp_check(tag, p, {exact_c}, 320u);
        }
    }

    // 4. Hardened Real-Prompt 4-Chip Prefill Benchmark at pos=0 (1 warmup chunk + strict 4-chip 850 MHz check!)
    if (bench_prefill_len > 0u) {
        rt.configure_page_table_for_batch(1u);
        const std::vector<uint32_t> real_ids = load_jsonl_prompt(prompt_jsonl, std::max<size_t>(bench_prefill_len, 2u * chunk_size));
        std::vector<uint32_t> warmup_toks(chunk_size);
        std::vector<uint32_t> bench_toks(bench_prefill_len);
        for (uint32_t i = 0u; i < chunk_size; ++i) {
            warmup_toks[i] = real_ids[(bench_prefill_len + i) % real_ids.size()];
        }
        for (uint32_t i = 0u; i < bench_prefill_len; ++i) {
            bench_toks[i] = real_ids[i % real_ids.size()];
        }
        if (!verify_prefill_fmax()) {
            all_pass = false;
        }
        // 1-chunk real-token warmup before timing
        rt.reset_slot(0u);
        rt.prefill_prompt(warmup_toks, 0u, 0u, chunk_size, true, max_blocks, false, nullptr, nullptr, nullptr);

        rt.reset_slot(0u);
        NcStepTiming bt{};
        // --- S5B_V2_PREFILL ---
        std::vector<float> bench_logits;
        rt.prefill_prompt(bench_toks, 0u, 0u, chunk_size, true, max_blocks, false, &bench_logits, nullptr, &bt);
        // --- /S5B_V2_PREFILL ---
        const double host_ms = bt.host_us / 1e3;
        const double mhz_ms = double(bt.aiclk_mhz) * 1e3;
        std::printf("\n=== Real-Prompt 4-Chip Silicon Prefill Benchmark pos=0 (C=%u, chunk=%u @ %u MHz, 4x%zu=%zu cores, src=%s) ===\n",
                    bench_prefill_len, chunk_size, bt.aiclk_mhz, rt.session().grid(0).coords.size(),
                    4u * rt.session().grid(0).coords.size(), prompt_jsonl.c_str());
        std::printf("  host_ms=%.2f  dev_ms=%.2f  tok/s=%.1f  | mixer=%.2f  ffn=%.2f  lmh=%.2f  norm=%.2f  eth=%.2f ms\n",
                    host_ms, double(bt.device_cycles) / mhz_ms, (1000.0 * double(bench_prefill_len)) / host_ms,
                    double(bt.stage_cycles[0]) / mhz_ms, double(bt.stage_cycles[1]) / mhz_ms,
                    double(bt.stage_cycles[2]) / mhz_ms, double(bt.stage_cycles[3]) / mhz_ms,
                    double(bt.eth_cycles) / mhz_ms);
        // --- S5B_V2_PREFILL ---
        if (!bench_logits.empty()) {
            uint32_t top1 = 0u;
            float best = bench_logits[0];
            uint64_t fnv = 14695981039346656037ULL;
            double l2 = 0.0;
            for (size_t i = 0; i < bench_logits.size(); ++i) {
                const float v = bench_logits[i];
                if (v > best) {
                    best = v;
                    top1 = uint32_t(i);
                }
                uint32_t bits = 0u;
                std::memcpy(&bits, &v, 4u);
                fnv ^= uint64_t(bits);
                fnv *= 1099511628211ULL;
                l2 += double(v) * double(v);
            }
            std::printf("  [LOGITS FP] top1=%u (%.4f)  l2=%.4f  fnv64=%016llx\n", top1, best, std::sqrt(l2),
                        (unsigned long long)fnv);
        }
        // --- /S5B_V2_PREFILL ---
        const double chunks = double((bench_prefill_len + chunk_size - 1u) / chunk_size);
        print_pf_profile(chunks, mhz_ms, "POS0");
    }

    // 5. Hardened Real-Prompt 0 -> N (8K / 32K / 128K) End-to-End Prefill TTFT + Full Sub-Phase Telemetry!
    if (bench_128k || bench_seq_len > 0u) {
        rt.configure_page_table_for_batch(1u);
        const uint32_t target_len = (bench_seq_len > 0u) ? bench_seq_len : (32u * chunk_size);
        const std::string &seq_jsonl = !prompt_128k_jsonl.empty() ? prompt_128k_jsonl : prompt_jsonl;
        const std::vector<uint32_t> real_ids = load_jsonl_prompt(seq_jsonl, target_len);
        const uint32_t total_len = std::min<uint32_t>(target_len, uint32_t(real_ids.size()));
        if (!verify_prefill_fmax()) {
            all_pass = false;
        }
        // 1-chunk warmup before timed run
        {
            std::vector<uint32_t> warm(real_ids.begin(),
                                       real_ids.begin() + std::min<size_t>(chunk_size, real_ids.size()));
            rt.reset_slot(0u);
            rt.prefill_prompt(warm, 0u, 0u, chunk_size, true, max_blocks, false, nullptr, nullptr, nullptr);
        }

        const bool want_prof = (std::getenv("NC_PROFILE") != nullptr) || profile_detail || !prof_json_path.empty();
        auto &s = const_cast<TtQb2Session &>(rt.session());

        struct ChunkRec {
            uint32_t pos = 0u;
            uint32_t cnt = 0u;
            uint32_t aiclk_mhz = 0u;
            double host_ms = 0.0;
            double dev_ms = 0.0;
            uint64_t stage_cyc[4]{};
            uint64_t eth_cyc = 0ull;
            uint64_t prof[NC_PROF_SLOTS]{};
            NcPfDetailProf det{};
        };

        for (uint32_t rep = 0u; rep < bench_repeats; ++rep) {
            rt.reset_slot(0u);
            double total_host_ms = 0.0;
            double total_dev_ms = 0.0;
            NcStepTiming last_st{};
            uint32_t last_pos = 0u;
            uint32_t last_cnt = 0u;
            std::vector<float> last_logits;
            std::vector<ChunkRec> recs;
            recs.reserve((total_len + chunk_size - 1u) / chunk_size);
            uint64_t prof_sum[NC_PROF_SLOTS]{};
            NcPfDetailProf det_sum{};
            det_sum.dsa_u16_min = ~0ull;
            uint64_t hash_total = 0ull;

            const auto t_e2e_0 = std::chrono::steady_clock::now();
            std::printf("\n=== Real-Prompt 0->%u Prefill TTFT [rep %u/%u] (chunk=%u, 4x%zu=%zu cores, detail=%u, src=%s) ===\n",
                        total_len, rep + 1u, bench_repeats, chunk_size, rt.session().grid(0).coords.size(),
                        4u * rt.session().grid(0).coords.size(), profile_detail ? 1u : 0u, seq_jsonl.c_str());
            for (uint32_t off = 0u; off < total_len; off += chunk_size) {
                const uint32_t cnt = std::min<uint32_t>(chunk_size, total_len - off);
                const bool is_last = (off + cnt == total_len);
                NcPrefillArgs a{};
                a.token_ids.assign(real_ids.begin() + ptrdiff_t(off), real_ids.begin() + ptrdiff_t(off + cnt));
                a.start_pos = off;
                a.slot = 0u;
                a.commit = true;
                a.run_lm_head = is_last;
                a.max_blocks = max_blocks;
                a.dump_snaps = false;
                a.profile_detail = profile_detail;
                NcStepTiming st{};
                rt.prefill_chunk(a, is_last ? &last_logits : nullptr, nullptr, &st);
                const double mhz_ms_c = double(st.aiclk_mhz) * 1e3;
                const double hm = st.host_us / 1e3;
                const double dm = double(st.device_cycles) / mhz_ms_c;
                total_host_ms += hm;
                total_dev_ms += dm;

                ChunkRec rec{};
                rec.pos = off;
                rec.cnt = cnt;
                rec.aiclk_mhz = st.aiclk_mhz;
                rec.host_ms = hm;
                rec.dev_ms = dm;
                for (int k = 0; k < 4; ++k) {
                    rec.stage_cyc[k] = st.stage_cycles[k];
                }
                rec.eth_cyc = st.eth_cycles;
                if (want_prof) {
                    s.read_l1(0u, s.grid(0u).coords[0], NC_PROF_ADDR, reinterpret_cast<uint8_t *>(rec.prof),
                              sizeof(rec.prof));
                    for (uint32_t k = 0u; k < NC_PROF_SLOTS; ++k) {
                        prof_sum[k] += rec.prof[k];
                    }
                }
                if (profile_detail) {
                    s.read_l1(0u, s.grid(0u).coords[0], NC_PF_PROF_DETAIL_ADDR, reinterpret_cast<uint8_t *>(&rec.det),
                              sizeof(rec.det));
                    det_sum.dsa_p1_blks_scanned += rec.det.dsa_p1_blks_scanned;
                    det_sum.dsa_p1_blks_waves += rec.det.dsa_p1_blks_waves;
                    det_sum.dsa_p2_groups += rec.det.dsa_p2_groups;
                    det_sum.dsa_p2_g16_groups += rec.det.dsa_p2_g16_groups;
                    det_sum.dsa_p2_toks += rec.det.dsa_p2_toks;
                    det_sum.dsa_p2_surv_union += rec.det.dsa_p2_surv_union;
                    det_sum.dsa_p2_surv_perq += rec.det.dsa_p2_surv_perq;
                    det_sum.dsa_u16_sum += rec.det.dsa_u16_sum;
                    if (rec.det.dsa_u16_min < det_sum.dsa_u16_min) {
                        det_sum.dsa_u16_min = rec.det.dsa_u16_min;
                    }
                    if (rec.det.dsa_u16_max > det_sum.dsa_u16_max) {
                        det_sum.dsa_u16_max = rec.det.dsa_u16_max;
                    }
                    det_sum.dsa_u8_sum += rec.det.dsa_u8_sum;
                    det_sum.dsa_u8_cnt += rec.det.dsa_u8_cnt;
                    det_sum.dsa_u4_sum += rec.det.dsa_u4_sum;
                    det_sum.dsa_u4_cnt += rec.det.dsa_u4_cnt;
                    det_sum.dsa_u1_sum += rec.det.dsa_u1_sum;
                    det_sum.dsa_u1_cnt += rec.det.dsa_u1_cnt;
                    det_sum.dsa_attn_blks_read += rec.det.dsa_attn_blks_read;
                    hash_total += rec.det.dsa_topk_set_hash;
                    det_sum.dsa_p2_cyc_prep += rec.det.dsa_p2_cyc_prep;
                    det_sum.dsa_p2_cyc_rescore += rec.det.dsa_p2_cyc_rescore;
                    det_sum.dsa_p2_cyc_compact += rec.det.dsa_p2_cyc_compact;
                    det_sum.dsa_p2_cyc_mqa += rec.det.dsa_p2_cyc_mqa;
                    det_sum.gdp_cyc_db += rec.det.gdp_cyc_db;
                    det_sum.gdp_cyc_conv += rec.det.gdp_cyc_conv;
                    det_sum.gdp_ssm_cyc_init += rec.det.gdp_ssm_cyc_init;
                    det_sum.gdp_ssm_cyc_p1_prep += rec.det.gdp_ssm_cyc_p1_prep;
                    det_sum.gdp_ssm_cyc_p1_trisc += rec.det.gdp_ssm_cyc_p1_trisc;
                    det_sum.gdp_ssm_cyc_box_sync += rec.det.gdp_ssm_cyc_box_sync;
                    det_sum.gdp_ssm_cyc_p2_xfer += rec.det.gdp_ssm_cyc_p2_xfer;
                    det_sum.gdp_ssm_cyc_p2_wait += rec.det.gdp_ssm_cyc_p2_wait;
                    det_sum.gdp_ssm_cyc_wb += rec.det.gdp_ssm_cyc_wb;
                    det_sum.wrww_cyc_erisc_rs += rec.det.wrww_cyc_erisc_rs;
                    det_sum.wrww_cyc_erisc_ag += rec.det.wrww_cyc_erisc_ag;
                    det_sum.wrww_cyc_p1_local += rec.det.wrww_cyc_p1_local;
                    det_sum.wrww_cyc_p23_local += rec.det.wrww_cyc_p23_local;
                    det_sum.mqa_cyc_setup += rec.det.mqa_cyc_setup;
                    det_sum.mqa_cyc_trisc_wait += rec.det.mqa_cyc_trisc_wait;
                    det_sum.mqa_cyc_dram_tail += rec.det.mqa_cyc_dram_tail;
                    det_sum.mqa_cyc_bnd += rec.det.mqa_cyc_bnd;
                    det_sum.mqa_cyc_t1_s1 += rec.det.mqa_cyc_t1_s1;
                    det_sum.mqa_cyc_t1_s2a += rec.det.mqa_cyc_t1_s2a;
                    det_sum.mqa_cyc_t1_s2b += rec.det.mqa_cyc_t1_s2b;
                    det_sum.mqa_cyc_t1_s3 += rec.det.mqa_cyc_t1_s3;
                }
                recs.push_back(rec);

                if (off == 0u || (off % (4u * chunk_size) == 0u) || is_last) {
                    std::printf("  chunk pos=%6u..%6u (C=%u @ %u MHz): host_ms=%.2f  dev_ms=%.2f  tok/s=%.1f  | "
                                "mixer=%.2f  ffn=%.2f  norm=%.2f  eth=%.2f ms",
                                off, off + cnt, cnt, st.aiclk_mhz, hm, dm, (1000.0 * double(cnt)) / hm,
                                double(st.stage_cycles[0]) / mhz_ms_c, double(st.stage_cycles[1]) / mhz_ms_c,
                                double(st.stage_cycles[3]) / mhz_ms_c, double(st.eth_cycles) / mhz_ms_c);
                    if (want_prof) {
                        std::printf("  | dsa(idx=%.1f rad=%.1f attn=%.1f tot=%.1f)",
                                    double(rec.prof[19]) / mhz_ms_c, double(rec.prof[20]) / mhz_ms_c,
                                    double(rec.prof[21] > (rec.prof[19] + rec.prof[20])
                                               ? (rec.prof[21] - rec.prof[19] - rec.prof[20])
                                               : 0ull) /
                                        mhz_ms_c,
                                    double(rec.prof[21]) / mhz_ms_c);
                    }
                    if (profile_detail && rec.det.dsa_p2_g16_groups > 0ull) {
                        const double surv_u = double(rec.det.dsa_p2_surv_union) /
                                              std::max(1.0, double(rec.det.dsa_p2_groups));
                        const double u16 = double(rec.det.dsa_u16_sum) / double(rec.det.dsa_p2_g16_groups);
                        const double u8 = double(rec.det.dsa_u8_sum) / std::max(1.0, double(rec.det.dsa_u8_cnt));
                        const double u4 = double(rec.det.dsa_u4_sum) / std::max(1.0, double(rec.det.dsa_u4_cnt));
                        const double u1 = double(rec.det.dsa_u1_sum) / std::max(1.0, double(rec.det.dsa_u1_cnt));
                        std::printf("  | surv=%.0f U16=%.1f U8=%.1f U4=%.1f U1=%.1f", surv_u, u16, u8, u4, u1);
                    }
                    std::printf("\n");
                    std::fflush(stdout);
                }
                last_st = st;
                last_pos = off;
                last_cnt = cnt;
            }
            const double wall_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_e2e_0).count();
            const double mhz_ms = double(last_st.aiclk_mhz) * 1e3;
            uint32_t top1 = 0u;
            float best = 0.0f;
            uint64_t fnv = 14695981039346656037ULL;
            double l2 = 0.0;
            if (!last_logits.empty()) {
                best = last_logits[0];
                for (size_t i = 0; i < last_logits.size(); ++i) {
                    const float v = last_logits[i];
                    if (v > best) {
                        best = v;
                        top1 = uint32_t(i);
                    }
                    uint32_t bits = 0u;
                    std::memcpy(&bits, &v, 4u);
                    fnv ^= uint64_t(bits);
                    fnv *= 1099511628211ULL;
                    l2 += double(v) * double(v);
                }
            }
            std::printf("  [SEQ SUMMARY] total_len=%u  chunks=%zu  e2e_wall_ms=%.1f (%.3f s)  sum_host_ms=%.1f  "
                        "sum_dev_ms=%.1f (%.3f s)  avg_tok/s=%.1f  clk=%u MHz\n",
                        total_len, recs.size(), wall_ms, wall_ms / 1e3, total_host_ms, total_dev_ms,
                        total_dev_ms / 1e3, (1000.0 * double(total_len)) / wall_ms, last_st.aiclk_mhz);
            if (!last_logits.empty()) {
                std::printf("  [LOGITS FP] top1=%u (%.4f)  l2=%.4f  fnv64=%016llx\n", top1, best, std::sqrt(l2),
                            (unsigned long long)fnv);
                if (!dump_logits_path.empty() && rep + 1u == bench_repeats) {
                    FILE *lf = std::fopen(dump_logits_path.c_str(), "wb");
                    if (lf != nullptr) {
                        std::fwrite(last_logits.data(), sizeof(float), last_logits.size(), lf);
                        std::fclose(lf);
                        std::printf("  [DUMP LOGITS] wrote %zu floats -> %s\n", last_logits.size(),
                                    dump_logits_path.c_str());
                    }
                }
            }
            std::printf("  [LAST CHUNK pos=%u C=%u @ %u MHz] host_ms=%.2f  dev_ms=%.2f  tok/s=%.1f\n", last_pos,
                        last_cnt, last_st.aiclk_mhz, last_st.host_us / 1e3, double(last_st.device_cycles) / mhz_ms,
                        (1000.0 * double(last_cnt)) / (last_st.host_us / 1e3));
            if (want_prof) {
                auto ms_s = [&](uint32_t i) { return double(prof_sum[i]) / mhz_ms; };
                std::printf("  [PROF SUM %zu chunks] gdp(gemm=%.1f db+cv=%.1f ssm=%.1f onrm=%.1f ar=%.1f) dsa=%.1f "
                            "moe(pre=%.1f sh=%.1f exp=%.1f red+ar=%.1f up+ar=%.1f) dense=%.1f wr=%.1f ww=%.1f "
                            "| cum(layout=%.1f coll=%.1f)\n"
                            "  [PROF SUM DSA+GATE] dsa(s12=%.1f s34=%.1f s5=%.1f w1_idx=%.1f w1_rad=%.1f w1_tot=%.1f "
                            "attn=%.1f) moe_gate=%.1f\n"
                            "  [PROF SUM MOE_EXP] w1=%.1f w2_rd=%.1f steal_z=%.1f w2_wt=%.1f nc_wt=%.1f sync=%.1f\n",
                            recs.size(), ms_s(0), ms_s(1), ms_s(2), ms_s(3), ms_s(4), ms_s(5), ms_s(6), ms_s(7),
                            ms_s(8), ms_s(9), ms_s(10), ms_s(11), ms_s(12), ms_s(13), ms_s(14), ms_s(15), ms_s(16),
                            ms_s(17), ms_s(18), ms_s(19), ms_s(20), ms_s(21),
                            double(prof_sum[21] > (prof_sum[19] + prof_sum[20])
                                       ? (prof_sum[21] - prof_sum[19] - prof_sum[20])
                                       : 0ull) /
                                mhz_ms,
                            ms_s(23), ms_s(24), ms_s(25), ms_s(26), ms_s(27), ms_s(28), ms_s(29));
            }
            if (profile_detail) {
                const double g16 = std::max(1.0, double(det_sum.dsa_p2_g16_groups));
                const double grps = std::max(1.0, double(det_sum.dsa_p2_groups));
                const double toks = std::max(1.0, double(det_sum.dsa_p2_toks));
                const double p1_gb = double(det_sum.dsa_p1_blks_waves) * 2176.0 / 1e9;
                const double p2_gb = double(det_sum.dsa_p2_surv_union) * 2176.0 / 1e9;
                const double attn_gb = double(det_sum.dsa_attn_blks_read) * 8704.0 / 1e9;
                std::printf("  [DSA_TELEM SUM] p1_blks=%llu (waves=%llu, %.2f GB/chip)  p2_surv_union=%llu "
                            "(mean=%.1f/grp, %.2f GB/chip)  p2_surv_perq=%.1f/tok\n"
                            "                  U16_mean=%.1f (min=%llu max=%llu)  U8_mean=%.1f  U4_mean=%.1f  "
                            "U1_mean=%.1f  attn_blks=%llu (%.2f GB/chip)  topk_set_hash=%016llx\n"
                            "  [DSA_P2_CORE0]  prep=%.1f ms  rescore=%.1f ms  compact=%.1f ms  mqa=%.1f ms\n"
                            "  [FIXED_DETAIL]  gdp(db=%.1f conv=%.1f ssm[init=%.1f p1_prep=%.1f p1_trisc=%.1f "
                            "box_sync=%.1f p2_xfer=%.1f p2_wait=%.1f wb=%.1f])  "
                            "wrww(p1_loc=%.1f p23_loc=%.1f erisc_rs=%.1f erisc_ag=%.1f)\n",
                            (unsigned long long)det_sum.dsa_p1_blks_scanned,
                            (unsigned long long)det_sum.dsa_p1_blks_waves, p1_gb,
                            (unsigned long long)det_sum.dsa_p2_surv_union,
                            double(det_sum.dsa_p2_surv_union) / grps, p2_gb,
                            double(det_sum.dsa_p2_surv_perq) / toks, double(det_sum.dsa_u16_sum) / g16,
                            (unsigned long long)(det_sum.dsa_u16_min == ~0ull ? 0ull : det_sum.dsa_u16_min),
                            (unsigned long long)det_sum.dsa_u16_max,
                            double(det_sum.dsa_u8_sum) / std::max(1.0, double(det_sum.dsa_u8_cnt)),
                            double(det_sum.dsa_u4_sum) / std::max(1.0, double(det_sum.dsa_u4_cnt)),
                            double(det_sum.dsa_u1_sum) / std::max(1.0, double(det_sum.dsa_u1_cnt)),
                            (unsigned long long)det_sum.dsa_attn_blks_read, attn_gb, (unsigned long long)hash_total,
                            double(det_sum.dsa_p2_cyc_prep) / mhz_ms, double(det_sum.dsa_p2_cyc_rescore) / mhz_ms,
                            double(det_sum.dsa_p2_cyc_compact) / mhz_ms, double(det_sum.dsa_p2_cyc_mqa) / mhz_ms,
                            double(det_sum.gdp_cyc_db) / mhz_ms, double(det_sum.gdp_cyc_conv) / mhz_ms,
                            double(det_sum.gdp_ssm_cyc_init) / mhz_ms, double(det_sum.gdp_ssm_cyc_p1_prep) / mhz_ms,
                            double(det_sum.gdp_ssm_cyc_p1_trisc) / mhz_ms,
                            double(det_sum.gdp_ssm_cyc_box_sync) / mhz_ms,
                            double(det_sum.gdp_ssm_cyc_p2_xfer) / mhz_ms,
                            double(det_sum.gdp_ssm_cyc_p2_wait) / mhz_ms, double(det_sum.gdp_ssm_cyc_wb) / mhz_ms,
                            double(det_sum.wrww_cyc_p1_local) / mhz_ms, double(det_sum.wrww_cyc_p23_local) / mhz_ms,
                            double(det_sum.wrww_cyc_erisc_rs) / mhz_ms, double(det_sum.wrww_cyc_erisc_ag) / mhz_ms);
                std::printf("  [MQA X-RAY Core0] setup=%.1f ms  trisc76u=%.1f ms (s1_qk+msk=%.1f  s2a_max=%.1f  "
                            "s2b_exp=%.1f  s3_pv=%.1f)  dram_tail=%.1f ms  bnd=%.1f ms\n",
                            double(det_sum.mqa_cyc_setup) / mhz_ms, double(det_sum.mqa_cyc_trisc_wait) / mhz_ms,
                            double(det_sum.mqa_cyc_t1_s1) / mhz_ms, double(det_sum.mqa_cyc_t1_s2a) / mhz_ms,
                            double(det_sum.mqa_cyc_t1_s2b) / mhz_ms, double(det_sum.mqa_cyc_t1_s3) / mhz_ms,
                            double(det_sum.mqa_cyc_dram_tail) / mhz_ms, double(det_sum.mqa_cyc_bnd) / mhz_ms);
            }

            if (!prof_json_path.empty() && rep + 1u == bench_repeats) {
                std::ofstream jf(prof_json_path);
                if (jf) {
                    jf << "{\n";
                    jf << "  \"total_len\": " << total_len << ",\n";
                    jf << "  \"chunk_size\": " << chunk_size << ",\n";
                    jf << "  \"num_cores_per_chip\": " << rt.session().grid(0).coords.size() << ",\n";
                    jf << "  \"aiclk_mhz\": " << last_st.aiclk_mhz << ",\n";
                    jf << "  \"profile_detail\": " << (profile_detail ? "true" : "false") << ",\n";
                    jf << "  \"prompt_jsonl\": \"" << seq_jsonl << "\",\n";
                    jf << "  \"e2e_wall_ms\": " << wall_ms << ",\n";
                    jf << "  \"sum_host_ms\": " << total_host_ms << ",\n";
                    jf << "  \"sum_dev_ms\": " << total_dev_ms << ",\n";
                    jf << "  \"top1\": " << top1 << ",\n";
                    jf << "  \"top1_val\": " << best << ",\n";
                    jf << "  \"logits_l2\": " << std::sqrt(l2) << ",\n";
                    char hbuf[32];
                    std::snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long)fnv);
                    jf << "  \"logits_fnv64\": \"" << hbuf << "\",\n";
                    std::snprintf(hbuf, sizeof(hbuf), "%016llx", (unsigned long long)hash_total);
                    jf << "  \"dsa_topk_set_hash\": \"" << hbuf << "\",\n";
                    jf << "  \"prof_sum\": [";
                    for (uint32_t k = 0u; k < NC_PROF_SLOTS; ++k) {
                        jf << (k ? ", " : "") << prof_sum[k];
                    }
                    jf << "],\n";
                    jf << "  \"chunks\": [\n";
                    for (size_t ci = 0; ci < recs.size(); ++ci) {
                        const auto &r = recs[ci];
                        jf << "    {\"pos\": " << r.pos << ", \"C\": " << r.cnt << ", \"aiclk_mhz\": " << r.aiclk_mhz
                           << ", \"host_ms\": " << r.host_ms << ", \"dev_ms\": " << r.dev_ms
                           << ", \"eth_cyc\": " << r.eth_cyc << ", \"stage_cyc\": [" << r.stage_cyc[0] << ", "
                           << r.stage_cyc[1] << ", " << r.stage_cyc[2] << ", " << r.stage_cyc[3] << "], \"prof\": [";
                        for (uint32_t k = 0u; k < NC_PROF_SLOTS; ++k) {
                            jf << (k ? "," : "") << r.prof[k];
                        }
                        jf << "]";
                        if (profile_detail) {
                            char chbuf[32];
                            std::snprintf(chbuf, sizeof(chbuf), "%016llx",
                                          (unsigned long long)r.det.dsa_topk_set_hash);
                            jf << ", \"detail\": {"
                               << "\"p1_blks\": " << r.det.dsa_p1_blks_scanned
                               << ", \"p1_waves\": " << r.det.dsa_p1_blks_waves
                               << ", \"p2_grps\": " << r.det.dsa_p2_groups
                               << ", \"p2_g16\": " << r.det.dsa_p2_g16_groups
                               << ", \"p2_toks\": " << r.det.dsa_p2_toks
                               << ", \"p2_surv_union\": " << r.det.dsa_p2_surv_union
                               << ", \"p2_surv_perq\": " << r.det.dsa_p2_surv_perq
                               << ", \"u16_sum\": " << r.det.dsa_u16_sum
                               << ", \"u16_min\": " << (r.det.dsa_u16_min == ~0ull ? 0ull : r.det.dsa_u16_min)
                               << ", \"u16_max\": " << r.det.dsa_u16_max
                               << ", \"u8_sum\": " << r.det.dsa_u8_sum << ", \"u8_cnt\": " << r.det.dsa_u8_cnt
                               << ", \"u4_sum\": " << r.det.dsa_u4_sum << ", \"u4_cnt\": " << r.det.dsa_u4_cnt
                               << ", \"u1_sum\": " << r.det.dsa_u1_sum << ", \"u1_cnt\": " << r.det.dsa_u1_cnt
                               << ", \"attn_blks\": " << r.det.dsa_attn_blks_read
                               << ", \"topk_set_hash\": \"" << chbuf << "\""
                               << ", \"p2_cyc_prep\": " << r.det.dsa_p2_cyc_prep
                               << ", \"p2_cyc_rescore\": " << r.det.dsa_p2_cyc_rescore
                               << ", \"p2_cyc_compact\": " << r.det.dsa_p2_cyc_compact
                               << ", \"p2_cyc_mqa\": " << r.det.dsa_p2_cyc_mqa
                               << ", \"gdp_db\": " << r.det.gdp_cyc_db
                               << ", \"gdp_conv\": " << r.det.gdp_cyc_conv
                               << ", \"gdp_ssm_init\": " << r.det.gdp_ssm_cyc_init
                               << ", \"gdp_ssm_p1_prep\": " << r.det.gdp_ssm_cyc_p1_prep
                               << ", \"gdp_ssm_p1_trisc\": " << r.det.gdp_ssm_cyc_p1_trisc
                               << ", \"gdp_ssm_box_sync\": " << r.det.gdp_ssm_cyc_box_sync
                               << ", \"gdp_ssm_p2_xfer\": " << r.det.gdp_ssm_cyc_p2_xfer
                               << ", \"gdp_ssm_p2_wait\": " << r.det.gdp_ssm_cyc_p2_wait
                               << ", \"gdp_ssm_wb\": " << r.det.gdp_ssm_cyc_wb
                               << ", \"wrww_erisc_rs\": " << r.det.wrww_cyc_erisc_rs
                               << ", \"wrww_erisc_ag\": " << r.det.wrww_cyc_erisc_ag
                               << ", \"wrww_p1_loc\": " << r.det.wrww_cyc_p1_local
                               << ", \"wrww_p23_loc\": " << r.det.wrww_cyc_p23_local
                               << ", \"layer_p1_blks\": [";
                            for (int l = 0; l < 8; ++l) {
                                jf << (l ? "," : "") << r.det.layer_p1_blks[l];
                            }
                            jf << "], \"layer_p2_surv\": [";
                            for (int l = 0; l < 8; ++l) {
                                jf << (l ? "," : "") << r.det.layer_p2_surv[l];
                            }
                            jf << "], \"layer_u16_sum\": [";
                            for (int l = 0; l < 8; ++l) {
                                jf << (l ? "," : "") << r.det.layer_u16_sum[l];
                            }
                            jf << "], \"layer_g16_cnt\": [";
                            for (int l = 0; l < 8; ++l) {
                                jf << (l ? "," : "") << r.det.layer_g16_cnt[l];
                            }
                            jf << "]}";
                        }
                        jf << "}" << (ci + 1 < recs.size() ? "," : "") << "\n";
                    }
                    jf << "  ]\n}\n";
                    std::printf("  [PROF JSON] wrote %s\n", prof_json_path.c_str());
                }
            }
        }
    }

    // 6. Continuous pos=0 C=4096 Worst-Case FPU Thermal Soak (Stage 7B 1 kHz 4-Gate PSU Certification)
    if (soak_sec > 0u) {
        rt.configure_page_table_for_batch(1u);
        const std::vector<uint32_t> real_ids = load_jsonl_prompt(prompt_jsonl, chunk_size);
        std::vector<uint32_t> soak_toks(chunk_size);
        for (uint32_t i = 0u; i < chunk_size; ++i) {
            soak_toks[i] = real_ids[i % real_ids.size()];
        }
        if (!verify_prefill_fmax()) {
            all_pass = false;
        }
        const auto t_soak_0 = std::chrono::steady_clock::now();
        uint32_t n_chunks = 0u;
        double sum_host_ms = 0.0;
        double sum_dev_ms = 0.0;
        uint32_t last_mhz = rt.prefill_fmax_mhz();
        double next_log_s = 10.0;
        std::printf("\n=== Continuous pos=0 C=%u Thermal Soak (>= %u s @ %u MHz) ===\n", chunk_size, soak_sec, last_mhz);
        std::fflush(stdout);
        while (true) {
            rt.reset_slot(0u);
            NcStepTiming st{};
            NcPrefillArgs a{};
            a.token_ids = soak_toks;
            a.start_pos = 0u;
            a.slot = 0u;
            a.commit = true;
            a.run_lm_head = true;
            a.max_blocks = max_blocks;
            a.dump_snaps = false;
            rt.prefill_chunk(a, nullptr, nullptr, &st);
            n_chunks += 1u;
            sum_host_ms += st.host_us / 1e3;
            last_mhz = st.aiclk_mhz;
            sum_dev_ms += double(st.device_cycles) / (double(st.aiclk_mhz) * 1e3);
            const double el_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_soak_0).count();
            if (el_s >= next_log_s || el_s >= double(soak_sec)) {
                std::printf("  [soak t=%.1fs] chunks=%u avg_host=%.2f ms avg_dev=%.2f ms tok/s=%.1f clk=%u MHz\n", el_s,
                            n_chunks, sum_host_ms / double(n_chunks), sum_dev_ms / double(n_chunks),
                            (1000.0 * double(chunk_size) * double(n_chunks)) / sum_host_ms, last_mhz);
                std::fflush(stdout);
                next_log_s += 10.0;
            }
            if (el_s >= double(soak_sec)) {
                break;
            }
        }
    }

    std::printf("\n[nc-verify-prefill] OVERALL: %s\n", all_pass ? "PASS" : "FAIL");
    return all_pass ? 0 : 1;
}

} // namespace nc

// --- S6_VISION ---
#include "nc_vis_host.h"
// --- /S6_VISION ---
