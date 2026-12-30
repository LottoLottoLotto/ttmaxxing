// SPDX-FileCopyrightText: 2026 Lottolabs
// SPDX-License-Identifier: Apache-2.0

// Multi-threaded Muse-Glimmer-1.5-30B safetensors -> GLQ1 converter + exact FP32 CPU reference dump.
#include "gl_spec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "../third_party/yyjson/yyjson.h"

namespace {

using namespace gl;

struct StTensor {
    uint32_t shard_idx = 0u;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t data_off = 0u;
    uint64_t nbytes = 0u;
};

struct MappedShard {
    std::string path;
    int fd = -1;
    void *base = nullptr;
    size_t size = 0u;
    ~MappedShard() {
        if (base != nullptr && base != MAP_FAILED) {
            ::munmap(base, size);
        }
        if (fd >= 0) {
            ::close(fd);
        }
    }
};

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

void pwrite_exact(int fd, uint64_t off, const void *src, size_t nbytes) {
    const auto *p = (const uint8_t *)src;
    size_t done = 0u;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(fd, p + done, nbytes - done, off_t(off + done));
        if (w <= 0) {
            throw std::runtime_error("Short pwrite while writing GLQ");
        }
        done += size_t(w);
    }
}

void parse_shard_header(const MappedShard &sh, uint32_t shard_idx,
                        std::unordered_map<std::string, StTensor> &out) {
    if (sh.size < 8u) {
        throw std::runtime_error("Shard too small: " + sh.path);
    }
    uint64_t hdr_len = 0u;
    std::memcpy(&hdr_len, sh.base, 8u);
    if (8u + hdr_len > sh.size) {
        throw std::runtime_error("Corrupt safetensors header: " + sh.path);
    }
    yyjson_doc *doc = yyjson_read((const char *)sh.base + 8u, size_t(hdr_len), 0);
    if (doc == nullptr) {
        throw std::runtime_error("Failed to parse safetensors JSON: " + sh.path);
    }
    yyjson_val *root = yyjson_doc_get_root(doc);
    yyjson_obj_iter it = yyjson_obj_iter_with(root);
    yyjson_val *key = nullptr;
    const uint64_t data_base = 8u + hdr_len;
    while ((key = yyjson_obj_iter_next(&it)) != nullptr) {
        const char *kstr = yyjson_get_str(key);
        if (kstr == nullptr || std::strcmp(kstr, "__metadata__") == 0) {
            continue;
        }
        yyjson_val *val = yyjson_obj_iter_get_val(key);
        yyjson_val *vdtype = yyjson_obj_get(val, "dtype");
        yyjson_val *vshape = yyjson_obj_get(val, "shape");
        yyjson_val *voffs = yyjson_obj_get(val, "data_offsets");
        if (!vdtype || !vshape || !voffs) {
            continue;
        }
        StTensor st{};
        st.shard_idx = shard_idx;
        st.dtype = yyjson_get_str(vdtype);
        size_t idx = 0u, max = 0u;
        yyjson_val *sv = nullptr;
        yyjson_arr_foreach(vshape, idx, max, sv) {
            st.shape.push_back(yyjson_get_uint(sv));
        }
        const uint64_t o0 = yyjson_get_uint(yyjson_arr_get(voffs, 0u));
        const uint64_t o1 = yyjson_get_uint(yyjson_arr_get(voffs, 1u));
        st.data_off = data_base + o0;
        st.nbytes = o1 - o0;
        out.emplace(std::string(kstr), std::move(st));
    }
    yyjson_doc_free(doc);
}

struct SafetensorsDir {
    std::vector<std::unique_ptr<MappedShard>> shards;
    std::unordered_map<std::string, StTensor> tensors;

    explicit SafetensorsDir(const std::string &dir) {
        const std::string idx_path = dir + "/model.safetensors.index.json";
        std::vector<std::string> files;
        std::ifstream ifs(idx_path);
        if (ifs) {
            std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            yyjson_doc *doc = yyjson_read(txt.data(), txt.size(), 0);
            if (!doc) {
                throw std::runtime_error("Failed to parse " + idx_path);
            }
            yyjson_val *wm = yyjson_obj_get(yyjson_doc_get_root(doc), "weight_map");
            std::unordered_map<std::string, uint32_t> file_to_idx;
            yyjson_obj_iter it = yyjson_obj_iter_with(wm);
            yyjson_val *k = nullptr;
            while ((k = yyjson_obj_iter_next(&it)) != nullptr) {
                const char *fname = yyjson_get_str(yyjson_obj_iter_get_val(k));
                if (fname && file_to_idx.find(fname) == file_to_idx.end()) {
                    file_to_idx.emplace(fname, uint32_t(files.size()));
                    files.emplace_back(fname);
                }
            }
            yyjson_doc_free(doc);
            std::sort(files.begin(), files.end());
        } else {
            files.emplace_back("model.safetensors");
        }

        for (uint32_t i = 0u; i < files.size(); ++i) {
            auto sh = std::make_unique<MappedShard>();
            sh->path = dir + "/" + files[i];
            sh->fd = ::open(sh->path.c_str(), O_RDONLY);
            if (sh->fd < 0) {
                throw std::runtime_error("Failed to open shard: " + sh->path);
            }
            struct stat st{};
            if (::fstat(sh->fd, &st) != 0) {
                throw std::runtime_error("fstat failed: " + sh->path);
            }
            sh->size = size_t(st.st_size);
            sh->base = ::mmap(nullptr, sh->size, PROT_READ, MAP_PRIVATE, sh->fd, 0);
            if (sh->base == MAP_FAILED) {
                sh->base = nullptr;
                throw std::runtime_error("mmap failed: " + sh->path);
            }
            parse_shard_header(*sh, i, tensors);
            shards.push_back(std::move(sh));
        }
    }

    const StTensor &get(const std::string &name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("Missing tensor in safetensors: " + name);
        }
        return it->second;
    }

    const uint8_t *ptr(const StTensor &t) const {
        return (const uint8_t *)shards[t.shard_idx]->base + t.data_off;
    }

    void release(const StTensor &t) const {
        if (t.nbytes < (256u << 10)) {
            return;
        }
        const uint64_t pg = 4096u;
        const uint64_t s = align_up(t.data_off, pg);
        const uint64_t e = (t.data_off + t.nbytes) & ~(pg - 1u);
        if (e > s) {
            ::madvise((uint8_t *)shards[t.shard_idx]->base + s, size_t(e - s), MADV_DONTNEED);
        }
    }
};

inline void pack_16_bf16_rows(const uint16_t *src, uint32_t rn, uint32_t cols, GlqFormat fmt, float *tmp_f32,
                              uint8_t *dst) {
    for (uint32_t r = 0u; r < rn; ++r) {
        const uint16_t *sr = src + size_t(r) * cols;
        float *dr = tmp_f32 + size_t(r) * cols;
        for (uint32_t c = 0u; c < cols; ++c) {
            dr[c] = nc::bf16_to_fp32(sr[c]);
        }
    }
    if (rn < 16u) {
        std::memset(tmp_f32 + size_t(rn) * cols, 0, size_t(16u - rn) * cols * sizeof(float));
    }
    if (fmt == GlqFormat::BFP4_STRIP) {
        nc::pack_bfp4_strip_chunked(tmp_f32, cols, dst);
    } else {
        nc::pack_bfp8_strip_chunked(tmp_f32, cols, dst);
    }
}

// Convert a single matrix [rows, cols] into bank-major layout:
// For bank b in 0..7, stores strips s = b, b+8, b+16, ... contiguously.
void pack_matrix_bank_major(const uint16_t *src, uint32_t rows, uint32_t padded_rows, uint32_t cols, GlqFormat fmt,
                            uint8_t *dst_all, uint32_t num_threads) {
    const uint32_t total_strips = padded_rows >> 4;
    if ((total_strips & 7u) != 0u) {
        throw std::runtime_error("padded_rows/16 must be divisible by 8");
    }
    const uint32_t spb = total_strips >> 3;
    const uint32_t sb = strip_bytes(cols, fmt);
    const size_t bank_bytes = size_t(spb) * sb;

    std::atomic<uint32_t> next_s{0u};
    const uint32_t nt = std::max(1u, std::min(num_threads, total_strips));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        workers.emplace_back([&]() {
            std::vector<float> tmp(size_t(16u) * cols, 0.0f);
            for (;;) {
                const uint32_t s = next_s.fetch_add(1u, std::memory_order_relaxed);
                if (s >= total_strips) {
                    break;
                }
                const uint32_t b = s & 7u;
                const uint32_t ls = s >> 3;
                uint8_t *dst = dst_all + size_t(b) * bank_bytes + size_t(ls) * sb;
                const uint32_t r0 = s * 16u;
                if (r0 >= rows) {
                    std::memset(dst, 0, sb);
                } else {
                    const uint32_t rn = std::min(16u, rows - r0);
                    pack_16_bf16_rows(src + size_t(r0) * cols, rn, cols, fmt, tmp.data(), dst);
                }
            }
        });
    }
    for (auto &w : workers) {
        w.join();
    }
}

// Convert concatenated QKV+Gate [4096+256+256+4096 = 8704, 6656] into bank-major layout.
void pack_qkvg_bank_major(const uint16_t *q, const uint16_t *k, const uint16_t *v, const uint16_t *g,
                          GlqFormat fmt, uint8_t *dst_all, uint32_t num_threads) {
    constexpr uint32_t total_strips = kQkvgDim >> 4; // 544
    constexpr uint32_t spb = total_strips >> 3;      // 68
    const uint32_t sb = strip_bytes(kDim, fmt);
    const size_t bank_bytes = size_t(spb) * sb;

    std::atomic<uint32_t> next_s{0u};
    const uint32_t nt = std::max(1u, std::min(num_threads, total_strips));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        workers.emplace_back([&]() {
            std::vector<float> tmp(size_t(16u) * kDim, 0.0f);
            for (;;) {
                const uint32_t s = next_s.fetch_add(1u, std::memory_order_relaxed);
                if (s >= total_strips) {
                    break;
                }
                const uint32_t r0 = s * 16u;
                const uint16_t *src = nullptr;
                if (r0 < kQDim) {
                    src = q + size_t(r0) * kDim;
                } else if (r0 < kQDim + kKvDim) {
                    src = k + size_t(r0 - kQDim) * kDim;
                } else if (r0 < kQDim + 2u * kKvDim) {
                    src = v + size_t(r0 - kQDim - kKvDim) * kDim;
                } else {
                    src = g + size_t(r0 - kQDim - 2u * kKvDim) * kDim;
                }
                const uint32_t b = s & 7u;
                const uint32_t ls = s >> 3;
                uint8_t *dst = dst_all + size_t(b) * bank_bytes + size_t(ls) * sb;
                pack_16_bf16_rows(src, 16u, kDim, fmt, tmp.data(), dst);
            }
        });
    }
    for (auto &w : workers) {
        w.join();
    }
}

// Convert MLP gate+up [19968, 6656] x 2 into strip-pair interleaved bank-major layout:
// For pair p in 0..1247, bank = p & 7, local_pair = p >> 3:
//   local strip 2*local_pair     = gate_proj strip p
//   local strip 2*local_pair + 1 = up_proj   strip p
void pack_mlp_gu_bank_major(const uint16_t *gate, const uint16_t *up, GlqFormat fmt, uint8_t *dst_all,
                            uint32_t num_threads) {
    constexpr uint32_t num_pairs = kInter >> 4; // 1248
    constexpr uint32_t spb = (num_pairs >> 3) * 2u; // 312 strips/bank
    const uint32_t sb = strip_bytes(kDim, fmt);
    const size_t bank_bytes = size_t(spb) * sb;

    std::atomic<uint32_t> next_p{0u};
    const uint32_t nt = std::max(1u, std::min(num_threads, num_pairs));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        workers.emplace_back([&]() {
            std::vector<float> tmp(size_t(16u) * kDim, 0.0f);
            for (;;) {
                const uint32_t p = next_p.fetch_add(1u, std::memory_order_relaxed);
                if (p >= num_pairs) {
                    break;
                }
                const uint32_t b = p & 7u;
                const uint32_t lp = p >> 3;
                uint8_t *dst_g = dst_all + size_t(b) * bank_bytes + size_t(lp * 2u) * sb;
                uint8_t *dst_u = dst_g + sb;
                pack_16_bf16_rows(gate + size_t(p * 16u) * kDim, 16u, kDim, fmt, tmp.data(), dst_g);
                pack_16_bf16_rows(up + size_t(p * 16u) * kDim, 16u, kDim, fmt, tmp.data(), dst_u);
            }
        });
    }
    for (auto &w : workers) {
        w.join();
    }
}

void pack_dflash_qkv_bank_major(const uint16_t *q, const uint16_t *k, const uint16_t *v, GlqFormat fmt,
                                uint8_t *dst_all, uint32_t num_threads) {
    constexpr uint32_t kDflashKvDim = 1024u;
    constexpr uint32_t kDflashQkvDim = kQDim + 2u * kDflashKvDim; // 6144
    constexpr uint32_t total_strips = kDflashQkvDim >> 4;         // 384
    constexpr uint32_t spb = total_strips >> 3;                   // 48
    const uint32_t sb = strip_bytes(kDim, fmt);
    const size_t bank_bytes = size_t(spb) * sb;

    std::atomic<uint32_t> next_s{0u};
    const uint32_t nt = std::max(1u, std::min(num_threads, total_strips));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        workers.emplace_back([&]() {
            std::vector<float> tmp(size_t(16u) * kDim, 0.0f);
            for (;;) {
                const uint32_t s = next_s.fetch_add(1u, std::memory_order_relaxed);
                if (s >= total_strips) break;
                const uint32_t r0 = s * 16u;
                const uint16_t *src = nullptr;
                if (r0 < kQDim) {
                    src = q + size_t(r0) * kDim;
                } else if (r0 < kQDim + kDflashKvDim) {
                    src = k + size_t(r0 - kQDim) * kDim;
                } else {
                    src = v + size_t(r0 - kQDim - kDflashKvDim) * kDim;
                }
                const uint32_t b = s & 7u;
                const uint32_t ls = s >> 3;
                uint8_t *dst = dst_all + size_t(b) * bank_bytes + size_t(ls) * sb;
                pack_16_bf16_rows(src, 16u, kDim, fmt, tmp.data(), dst);
            }
        });
    }
    for (auto &w : workers) w.join();
}

// Pack column slice [rows, slice_cols] starting at col_off of a [rows, total_cols] BF16 matrix into bank-major layout.
void pack_col_slice_bank_major(const uint16_t *src, uint32_t rows, uint32_t total_cols, uint32_t col_off,
                               uint32_t slice_cols, GlqFormat fmt, uint8_t *dst_all, uint32_t num_threads) {
    const uint32_t total_strips = rows >> 4;
    const uint32_t spb = total_strips >> 3;
    const uint32_t sb = strip_bytes(slice_cols, fmt);
    const size_t bank_bytes = size_t(spb) * sb;

    std::atomic<uint32_t> next_s{0u};
    const uint32_t nt = std::max(1u, std::min(num_threads, total_strips));
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (uint32_t ti = 0u; ti < nt; ++ti) {
        workers.emplace_back([&]() {
            std::vector<uint16_t> slice_rows(size_t(16u) * slice_cols);
            std::vector<float> tmp(size_t(16u) * slice_cols, 0.0f);
            for (;;) {
                const uint32_t s = next_s.fetch_add(1u, std::memory_order_relaxed);
                if (s >= total_strips) break;
                const uint32_t r0 = s * 16u;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    std::memcpy(slice_rows.data() + size_t(r) * slice_cols,
                                src + size_t(r0 + r) * total_cols + col_off, slice_cols * sizeof(uint16_t));
                }
                const uint32_t b = s & 7u;
                const uint32_t ls = s >> 3;
                uint8_t *dst = dst_all + size_t(b) * bank_bytes + size_t(ls) * sb;
                pack_16_bf16_rows(slice_rows.data(), 16u, slice_cols, fmt, tmp.data(), dst);
            }
        });
    }
    for (auto &w : workers) w.join();
}

std::vector<float> read_tensor_f32(const SafetensorsDir &sd, const std::string &name) {
    const StTensor &t = sd.get(name);
    size_t n = 1u;
    for (uint64_t d : t.shape) n *= size_t(d);
    std::vector<float> out(n);
    const uint8_t *p = sd.ptr(t);
    if (t.dtype == "BF16") {
        const auto *bp = (const uint16_t *)p;
        for (size_t i = 0u; i < n; ++i) out[i] = nc::bf16_to_fp32(bp[i]);
    } else if (t.dtype == "F32") {
        std::memcpy(out.data(), p, n * sizeof(float));
    } else {
        throw std::runtime_error("Unsupported dtype " + t.dtype + " for " + name);
    }
    return out;
}

std::vector<float> read_norm_f32(const SafetensorsDir &sd, const std::string &name, bool add_one) {
    const StTensor &t = sd.get(name);
    const uint32_t n = uint32_t(t.shape[0]);
    std::vector<float> out(n);
    const uint8_t *p = sd.ptr(t);
    if (t.dtype == "BF16") {
        const auto *bp = (const uint16_t *)p;
        for (uint32_t i = 0u; i < n; ++i) {
            out[i] = nc::bf16_to_fp32(bp[i]) + (add_one ? 1.0f : 0.0f);
        }
    } else if (t.dtype == "F32") {
        const auto *fp = (const float *)p;
        for (uint32_t i = 0u; i < n; ++i) {
            out[i] = fp[i] + (add_one ? 1.0f : 0.0f);
        }
    } else {
        throw std::runtime_error("Unsupported norm dtype " + t.dtype + " for " + name);
    }
    return out;
}

GlqFormat parse_fmt(const char *s) {
    if (std::strcmp(s, "bfp8") == 0) {
        return GlqFormat::BFP8_STRIP;
    }
    if (std::strcmp(s, "bfp4") == 0) {
        return GlqFormat::BFP4_STRIP;
    }
    throw std::runtime_error(std::string("Unknown format: ") + s);
}

void write_glq(const std::string &hf_dir, const std::string &out_path, uint32_t num_layers, GlqFormat attn_fmt,
               GlqFormat mlp_fmt, GlqFormat lmhead_fmt, uint32_t threads) {
    const auto t0 = std::chrono::steady_clock::now();
    SafetensorsDir sd(hf_dir);
    std::printf("[gl_convert] Opened %zu safetensors shards (%zu tensors) from %s\n",
                sd.shards.size(), sd.tensors.size(), hf_dir.c_str());

    // Plan entries deterministically
    std::vector<GlqEntry> entries;
    auto add_entry = [&](const std::string &name, GlqFormat fmt, uint32_t rows, uint32_t cols, uint32_t num_strips,
                         uint32_t sb, uint32_t layer_idx, uint64_t size_bytes, uint32_t flags) {
        GlqEntry e{};
        std::strncpy(e.name, name.c_str(), sizeof(e.name) - 1u);
        e.format = uint32_t(fmt);
        e.rows = rows;
        e.cols = cols;
        e.num_strips = num_strips;
        e.strip_bytes = sb;
        e.layer_idx = layer_idx;
        e.size_bytes = size_bytes;
        e.flags = flags;
        entries.push_back(e);
    };

    // Global entries
    add_entry("embed_tokens", GlqFormat::BF16, kVocabSize, kDim, 0u, 0u, 0xFFFFFFFFu,
              uint64_t(kVocabSize) * kDim * 2u, 0u);
    add_entry("norm_final", GlqFormat::F32, kDim, 1u, 0u, 0u, 0xFFFFFFFFu, uint64_t(kDim) * 4u, 0u);
    const uint32_t lmh_sb = strip_bytes(kDim, lmhead_fmt);
    const uint32_t lmh_strips = kVocabPadded >> 4;
    add_entry("lm_head", lmhead_fmt, kVocabSize, kDim, lmh_strips, lmh_sb, 0xFFFFFFFFu,
              uint64_t(lmh_strips) * lmh_sb, kGlqFlagBankMajor);

    // Per-layer entries
    const uint32_t qkvg_sb = strip_bytes(kDim, attn_fmt);
    const uint32_t o_sb = strip_bytes(kQDim, attn_fmt);
    const uint32_t gu_sb = strip_bytes(kDim, mlp_fmt);
    const uint32_t dn_sb = strip_bytes(kInter, mlp_fmt);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        add_entry(p + "norm_in", GlqFormat::F32, kDim, 1u, 0u, 0u, l, uint64_t(kDim) * 4u, 0u);
        add_entry(p + "norm_post_attn", GlqFormat::F32, kDim, 1u, 0u, 0u, l, uint64_t(kDim) * 4u, 0u);
        add_entry(p + "norm_pre_ff", GlqFormat::F32, kDim, 1u, 0u, 0u, l, uint64_t(kDim) * 4u, 0u);
        add_entry(p + "norm_post_ff", GlqFormat::F32, kDim, 1u, 0u, 0u, l, uint64_t(kDim) * 4u, 0u);
        add_entry(p + "qkvg", attn_fmt, kQkvgDim, kDim, kQkvgDim >> 4, qkvg_sb, l,
                  uint64_t(kQkvgDim >> 4) * qkvg_sb, kGlqFlagBankMajor);
        add_entry(p + "o_proj", attn_fmt, kDim, kQDim, kDim >> 4, o_sb, l,
                  uint64_t(kDim >> 4) * o_sb, kGlqFlagBankMajor);
        add_entry(p + "mlp_gu", mlp_fmt, kInter * 2u, kDim, (kInter * 2u) >> 4, gu_sb, l,
                  uint64_t((kInter * 2u) >> 4) * gu_sb, kGlqFlagBankMajor);
        add_entry(p + "mlp_down", mlp_fmt, kDim, kInter, kDim >> 4, dn_sb, l,
                  uint64_t(kDim >> 4) * dn_sb, kGlqFlagBankMajor);
    }

    const uint64_t table_off = align_up(sizeof(GlqHeader), 64u);
    uint64_t cur_off = align_up(table_off + uint64_t(entries.size()) * sizeof(GlqEntry), 4096u);
    const uint64_t data_off = cur_off;
    for (auto &e : entries) {
        e.offset = cur_off;
        cur_off = align_up(cur_off + e.size_bytes, 4096u);
    }

    const int fd = ::open(out_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) {
        throw std::runtime_error("Failed to create output GLQ: " + out_path);
    }
    if (::ftruncate(fd, off_t(cur_off)) != 0) {
        ::close(fd);
        throw std::runtime_error("ftruncate failed on " + out_path);
    }

    auto find_entry = [&](const std::string &name) -> const GlqEntry & {
        for (const auto &e : entries) {
            if (name == e.name) {
                return e;
            }
        }
        throw std::runtime_error("Internal missing entry: " + name);
    };

    // 1. Write embed_tokens (raw BF16) + norm_final (raw FP32, uncentered!)
    {
        const auto &t_emb = sd.get("model.language_model.embed_tokens.weight");
        const auto &e_emb = find_entry("embed_tokens");
        pwrite_exact(fd, e_emb.offset, sd.ptr(t_emb), size_t(e_emb.size_bytes));
        sd.release(t_emb);

        const auto nf = read_norm_f32(sd, "model.language_model.norm.weight", false);
        const auto &e_nf = find_entry("norm_final");
        pwrite_exact(fd, e_nf.offset, nf.data(), size_t(e_nf.size_bytes));
        std::printf("[gl_convert] Wrote embed_tokens (%.1f MB) + norm_final\n",
                    double(e_emb.size_bytes) / 1e6);
        std::fflush(stdout);
    }

    // 2. Write lm_head
    {
        const auto &t_lmh = sd.get("lm_head.weight");
        const auto &e_lmh = find_entry("lm_head");
        std::vector<uint8_t> buf(size_t(e_lmh.size_bytes));
        pack_matrix_bank_major((const uint16_t *)sd.ptr(t_lmh), kVocabSize, kVocabPadded, kDim, lmhead_fmt,
                               buf.data(), threads);
        pwrite_exact(fd, e_lmh.offset, buf.data(), buf.size());
        sd.release(t_lmh);
        std::printf("[gl_convert] Wrote lm_head (%.1f MB)\n", double(buf.size()) / 1e6);
        std::fflush(stdout);
    }

    // 3. Write layers 0..num_layers-1
    std::vector<uint8_t> scratch_buf;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        const std::string hp = "model.language_model.layers." + std::to_string(l) + ".";
        const std::string gp = "L" + std::to_string(l) + ".";

        // Norms (all 4 per-layer norms are centered: store 1.0f + w!)
        for (const auto &[hf_sub, gl_sub] : std::array<std::pair<const char *, const char *>, 4>{{
                 {"input_layernorm.weight", "norm_in"},
                 {"post_attention_layernorm.weight", "norm_post_attn"},
                 {"pre_feedforward_layernorm.weight", "norm_pre_ff"},
                 {"post_feedforward_layernorm.weight", "norm_post_ff"},
             }}) {
            auto v = read_norm_f32(sd, hp + hf_sub, true);
            const auto &e = find_entry(gp + gl_sub);
            pwrite_exact(fd, e.offset, v.data(), size_t(e.size_bytes));
        }

        // QKV+Gate fused
        {
            const auto &tq = sd.get(hp + "self_attn.q_proj.weight");
            const auto &tk = sd.get(hp + "self_attn.k_proj.weight");
            const auto &tv = sd.get(hp + "self_attn.v_proj.weight");
            const auto &tg = sd.get(hp + "self_attn.gate_proj.weight");
            const auto &e = find_entry(gp + "qkvg");
            scratch_buf.resize(size_t(e.size_bytes));
            pack_qkvg_bank_major((const uint16_t *)sd.ptr(tq), (const uint16_t *)sd.ptr(tk),
                                 (const uint16_t *)sd.ptr(tv), (const uint16_t *)sd.ptr(tg),
                                 attn_fmt, scratch_buf.data(), threads);
            pwrite_exact(fd, e.offset, scratch_buf.data(), scratch_buf.size());
            sd.release(tq);
            sd.release(tk);
            sd.release(tv);
            sd.release(tg);
        }

        // O proj
        {
            const auto &to = sd.get(hp + "self_attn.o_proj.weight");
            const auto &e = find_entry(gp + "o_proj");
            scratch_buf.resize(size_t(e.size_bytes));
            pack_matrix_bank_major((const uint16_t *)sd.ptr(to), kDim, kDim, kQDim, attn_fmt,
                                   scratch_buf.data(), threads);
            pwrite_exact(fd, e.offset, scratch_buf.data(), scratch_buf.size());
            sd.release(to);
        }

        // MLP gate+up interleaved
        {
            const auto &tg = sd.get(hp + "mlp.gate_proj.weight");
            const auto &tu = sd.get(hp + "mlp.up_proj.weight");
            const auto &e = find_entry(gp + "mlp_gu");
            scratch_buf.resize(size_t(e.size_bytes));
            pack_mlp_gu_bank_major((const uint16_t *)sd.ptr(tg), (const uint16_t *)sd.ptr(tu),
                                   mlp_fmt, scratch_buf.data(), threads);
            pwrite_exact(fd, e.offset, scratch_buf.data(), scratch_buf.size());
            sd.release(tg);
            sd.release(tu);
        }

        // MLP down
        {
            const auto &td = sd.get(hp + "mlp.down_proj.weight");
            const auto &e = find_entry(gp + "mlp_down");
            scratch_buf.resize(size_t(e.size_bytes));
            pack_matrix_bank_major((const uint16_t *)sd.ptr(td), kDim, kDim, kInter, mlp_fmt,
                                   scratch_buf.data(), threads);
            pwrite_exact(fd, e.offset, scratch_buf.data(), scratch_buf.size());
            sd.release(td);
        }

        if ((l + 1u) % 4u == 0u || l + 1u == num_layers) {
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("[gl_convert] Layer %u/%u packed (%.1f s)\n", l + 1u, num_layers, dt);
            std::fflush(stdout);
        }
    }

    // 4. Write header and table
    GlqHeader hdr{};
    hdr.magic = kGlqMagic;
    hdr.version = kGlqVersion;
    hdr.num_tensors = uint32_t(entries.size());
    hdr.num_layers = num_layers;
    hdr.dim = kDim;
    hdr.inter_dim = kInter;
    hdr.vocab_size = kVocabSize;
    hdr.vocab_padded = kVocabPadded;
    hdr.attn_fmt = uint32_t(attn_fmt);
    hdr.mlp_fmt = uint32_t(mlp_fmt);
    hdr.lmhead_fmt = uint32_t(lmhead_fmt);
    hdr.table_offset = table_off;
    hdr.data_offset = data_off;
    hdr.total_bytes = cur_off;

    pwrite_exact(fd, 0u, &hdr, sizeof(hdr));
    pwrite_exact(fd, table_off, entries.data(), entries.size() * sizeof(GlqEntry));
    ::close(fd);

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[gl_convert] DONE: %s (%.2f GB, %u layers, %.1f s)\n",
                out_path.c_str(), double(cur_off) / 1e9, num_layers, dt);
}

void write_dflash_glq(const std::string &hf_dir, const std::string &out_path, GlqFormat attn_fmt, GlqFormat mlp_fmt,
                      uint32_t threads) {
    const auto t0 = std::chrono::steady_clock::now();
    SafetensorsDir sd(hf_dir);
    constexpr uint32_t kNumDraftLayers = 5u;
    constexpr uint32_t kConvProjRows = 1664u; // 2 * 2 * 416 = 104 strips = 13/bank
    constexpr uint32_t kDflashQkvDim = 6144u; // 4096 + 1024 + 1024 = 384 strips = 48/bank
    constexpr uint32_t kSelRank = 256u;

    std::vector<GlqEntry> entries;
    auto add_entry = [&](const std::string &name, GlqFormat fmt, uint32_t rows, uint32_t cols, uint32_t num_strips,
                         uint32_t layer_idx, uint64_t size_bytes, uint32_t flags) {
        GlqEntry e{};
        std::snprintf(e.name, sizeof(e.name), "%s", name.c_str());
        e.format = uint32_t(fmt);
        e.rows = rows;
        e.cols = cols;
        e.num_strips = num_strips;
        e.strip_bytes = (num_strips > 0u) ? strip_bytes(cols, fmt) : 0u;
        e.layer_idx = layer_idx;
        e.size_bytes = size_bytes;
        e.flags = flags;
        entries.push_back(e);
    };

    // Global drafter weights
    add_entry("hidden_norm", GlqFormat::F32, kDim, 1u, 0u, 0xFFFFFFFFu, uint64_t(kDim) * 4u, 0u);
    add_entry("norm", GlqFormat::F32, kDim, 1u, 0u, 0xFFFFFFFFu, uint64_t(kDim) * 4u, 0u);
    for (uint32_t t = 0u; t < 5u; ++t) {
        add_entry("fc." + std::to_string(t), attn_fmt, kDim, kDim, kDim >> 4, 0xFFFFFFFFu,
                  uint64_t(kDim >> 4) * strip_bytes(kDim, attn_fmt), kGlqFlagBankMajor);
    }
    // Host-RAM candidate selector weights
    add_entry("sel.hidden_proj", GlqFormat::F32, kSelRank, kDim, 0u, 0xFFFFFFFFu, uint64_t(kSelRank) * kDim * 4u, 0u);
    add_entry("sel.pred_cb", GlqFormat::BF16, kVocabSize, kSelRank, 0u, 0xFFFFFFFFu, uint64_t(kVocabSize) * kSelRank * 2u, 0u);
    add_entry("sel.succ_cb", GlqFormat::BF16, kVocabSize, kSelRank, 0u, 0xFFFFFFFFu, uint64_t(kVocabSize) * kSelRank * 2u, 0u);

    for (uint32_t l = 0u; l < kNumDraftLayers; ++l) {
        const std::string p = "D" + std::to_string(l) + ".";
        add_entry(p + "norm_in", GlqFormat::F32, kDim, 1u, 0u, l, uint64_t(kDim) * 4u, 0u);
        add_entry(p + "norm_post_attn", GlqFormat::F32, kDim, 1u, 0u, l, uint64_t(kDim) * 4u, 0u);
        add_entry(p + "q_norm", GlqFormat::F32, kHeadDim, 1u, 0u, l, uint64_t(kHeadDim) * 4u, 0u);
        add_entry(p + "k_norm", GlqFormat::F32, kHeadDim, 1u, 0u, l, uint64_t(kHeadDim) * 4u, 0u);
        add_entry(p + "attn_conv_base", GlqFormat::F32, 4u, kDim, 0u, l, uint64_t(4u) * kDim * 4u, 0u);
        add_entry(p + "mlp_conv_base", GlqFormat::F32, 4u, kDim, 0u, l, uint64_t(4u) * kDim * 4u, 0u);
        add_entry(p + "attn_conv_proj", attn_fmt, kConvProjRows, kDim, kConvProjRows >> 4, l,
                  uint64_t(kConvProjRows >> 4) * strip_bytes(kDim, attn_fmt), kGlqFlagBankMajor);
        add_entry(p + "mlp_conv_proj", attn_fmt, kConvProjRows, kDim, kConvProjRows >> 4, l,
                  uint64_t(kConvProjRows >> 4) * strip_bytes(kDim, attn_fmt), kGlqFlagBankMajor);
        add_entry(p + "qkv", attn_fmt, kDflashQkvDim, kDim, kDflashQkvDim >> 4, l,
                  uint64_t(kDflashQkvDim >> 4) * strip_bytes(kDim, attn_fmt), kGlqFlagBankMajor);
        add_entry(p + "o_proj", attn_fmt, kDim, kQDim, kDim >> 4, l,
                  uint64_t(kDim >> 4) * strip_bytes(kQDim, attn_fmt), kGlqFlagBankMajor);
        add_entry(p + "mlp_gu", mlp_fmt, 2u * kInter, kDim, (2u * kInter) >> 4, l,
                  uint64_t((2u * kInter) >> 4) * strip_bytes(kDim, mlp_fmt), kGlqFlagBankMajor);
        add_entry(p + "mlp_down", mlp_fmt, kDim, kInter, kDim >> 4, l,
                  uint64_t(kDim >> 4) * strip_bytes(kInter, mlp_fmt), kGlqFlagBankMajor);
    }

    const uint64_t table_off = align_up(sizeof(GlqHeader), 4096u);
    const uint64_t data_off = align_up(table_off + entries.size() * sizeof(GlqEntry), 4096u);
    uint64_t cur_off = data_off;
    for (auto &e : entries) {
        e.offset = cur_off;
        cur_off = align_up(cur_off + e.size_bytes, 4096u);
    }

    const int fd = ::open(out_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) throw std::runtime_error("Failed to create " + out_path);
    if (::ftruncate(fd, off_t(cur_off)) != 0) {
        ::close(fd);
        throw std::runtime_error("ftruncate failed on " + out_path);
    }

    auto find_entry = [&](const std::string &name) -> const GlqEntry & {
        for (const auto &e : entries) {
            if (name == e.name) return e;
        }
        throw std::runtime_error("Missing entry: " + name);
    };

    // Global norms + fc slices + selector tables
    {
        auto hn = read_norm_f32(sd, "hidden_norm.weight", false);
        pwrite_exact(fd, find_entry("hidden_norm").offset, hn.data(), hn.size() * 4u);
        auto fn = read_norm_f32(sd, "norm.weight", false);
        pwrite_exact(fd, find_entry("norm").offset, fn.data(), fn.size() * 4u);

        const auto &tfc = sd.get("fc.weight");
        std::vector<uint8_t> buf;
        for (uint32_t t = 0u; t < 5u; ++t) {
            const auto &e = find_entry("fc." + std::to_string(t));
            buf.resize(size_t(e.size_bytes));
            pack_col_slice_bank_major((const uint16_t *)sd.ptr(tfc), kDim, 5u * kDim, t * kDim, kDim, attn_fmt,
                                      buf.data(), threads);
            pwrite_exact(fd, e.offset, buf.data(), buf.size());
        }
        sd.release(tfc);

        auto hp = read_tensor_f32(sd, "candidate_selector.hidden_projection.weight");
        pwrite_exact(fd, find_entry("sel.hidden_proj").offset, hp.data(), hp.size() * 4u);

        const auto &tp = sd.get("candidate_selector.predecessor_codebook");
        pwrite_exact(fd, find_entry("sel.pred_cb").offset, sd.ptr(tp), size_t(find_entry("sel.pred_cb").size_bytes));
        sd.release(tp);

        const auto &ts = sd.get("candidate_selector.successor_codebook");
        pwrite_exact(fd, find_entry("sel.succ_cb").offset, sd.ptr(ts), size_t(find_entry("sel.succ_cb").size_bytes));
        sd.release(ts);
    }

    std::vector<uint8_t> scratch;
    for (uint32_t l = 0u; l < kNumDraftLayers; ++l) {
        const std::string hp = "layers." + std::to_string(l) + ".";
        const std::string gp = "D" + std::to_string(l) + ".";

        auto ni = read_norm_f32(sd, hp + "input_layernorm.weight", false);
        pwrite_exact(fd, find_entry(gp + "norm_in").offset, ni.data(), ni.size() * 4u);
        auto np = read_norm_f32(sd, hp + "post_attention_layernorm.weight", false);
        pwrite_exact(fd, find_entry(gp + "norm_post_attn").offset, np.data(), np.size() * 4u);
        auto qn = read_norm_f32(sd, hp + "self_attn.q_norm.weight", false);
        pwrite_exact(fd, find_entry(gp + "q_norm").offset, qn.data(), qn.size() * 4u);
        auto kn = read_norm_f32(sd, hp + "self_attn.k_norm.weight", false);
        pwrite_exact(fd, find_entry(gp + "k_norm").offset, kn.data(), kn.size() * 4u);

        auto acb = read_tensor_f32(sd, hp + "attention_conv.base_kernel");
        pwrite_exact(fd, find_entry(gp + "attn_conv_base").offset, acb.data(), acb.size() * 4u);
        auto mcb = read_tensor_f32(sd, hp + "mlp_conv.base_kernel");
        pwrite_exact(fd, find_entry(gp + "mlp_conv_base").offset, mcb.data(), mcb.size() * 4u);

        auto pack_plain = [&](const std::string &sf_name, const std::string &gl_name, uint32_t rows, uint32_t cols,
                              GlqFormat fmt) {
            const auto &t = sd.get(sf_name);
            const auto &e = find_entry(gl_name);
            scratch.resize(size_t(e.size_bytes));
            pack_matrix_bank_major((const uint16_t *)sd.ptr(t), rows, rows, cols, fmt, scratch.data(), threads);
            pwrite_exact(fd, e.offset, scratch.data(), scratch.size());
            sd.release(t);
        };
        pack_plain(hp + "attention_conv.kernel_projection.weight", gp + "attn_conv_proj", kConvProjRows, kDim, attn_fmt);
        pack_plain(hp + "mlp_conv.kernel_projection.weight", gp + "mlp_conv_proj", kConvProjRows, kDim, attn_fmt);
        pack_plain(hp + "self_attn.o_proj.weight", gp + "o_proj", kDim, kQDim, attn_fmt);
        pack_plain(hp + "mlp.down_proj.weight", gp + "mlp_down", kDim, kInter, mlp_fmt);

        {
            const auto &tq = sd.get(hp + "self_attn.q_proj.weight");
            const auto &tk = sd.get(hp + "self_attn.k_proj.weight");
            const auto &tv = sd.get(hp + "self_attn.v_proj.weight");
            const auto &e = find_entry(gp + "qkv");
            scratch.resize(size_t(e.size_bytes));
            pack_dflash_qkv_bank_major((const uint16_t *)sd.ptr(tq), (const uint16_t *)sd.ptr(tk),
                                       (const uint16_t *)sd.ptr(tv), attn_fmt, scratch.data(), threads);
            pwrite_exact(fd, e.offset, scratch.data(), scratch.size());
            sd.release(tq);
            sd.release(tk);
            sd.release(tv);
        }
        {
            const auto &tg = sd.get(hp + "mlp.gate_proj.weight");
            const auto &tu = sd.get(hp + "mlp.up_proj.weight");
            const auto &e = find_entry(gp + "mlp_gu");
            scratch.resize(size_t(e.size_bytes));
            pack_mlp_gu_bank_major((const uint16_t *)sd.ptr(tg), (const uint16_t *)sd.ptr(tu), mlp_fmt,
                                   scratch.data(), threads);
            pwrite_exact(fd, e.offset, scratch.data(), scratch.size());
            sd.release(tg);
            sd.release(tu);
        }
        std::printf("[gl_convert] DFlash2 layer %u/%u packed\n", l + 1u, kNumDraftLayers);
        std::fflush(stdout);
    }

    GlqHeader hdr{};
    hdr.magic = kGlqMagic;
    hdr.version = kGlqVersion;
    hdr.num_tensors = uint32_t(entries.size());
    hdr.num_layers = kNumDraftLayers;
    hdr.dim = kDim;
    hdr.inter_dim = kInter;
    hdr.vocab_size = kVocabSize;
    hdr.vocab_padded = kVocabPadded;
    hdr.attn_fmt = uint32_t(attn_fmt);
    hdr.mlp_fmt = uint32_t(mlp_fmt);
    hdr.lmhead_fmt = uint32_t(attn_fmt);
    hdr.flags = 2u; // DFlash2 drafter GLQ
    hdr.table_offset = table_off;
    hdr.data_offset = data_off;
    hdr.total_bytes = cur_off;
    pwrite_exact(fd, 0u, &hdr, sizeof(hdr));
    pwrite_exact(fd, table_off, entries.data(), entries.size() * sizeof(GlqEntry));
    ::close(fd);

    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[gl_convert] DONE DFlash2: %s (%.2f GB, %u layers, %.1f s)\n",
                out_path.c_str(), double(cur_off) / 1e9, kNumDraftLayers, dt);
}

} // namespace

int main(int argc, char **argv) {
    std::string mode = "target";
    std::string hf_dir = "/var/tmp/muse-glimmer-1.5/hf/Muse-Glimmer-1.5-30B";
    std::string out_path = "/var/tmp/muse-glimmer-1.5/glimmer_52L_m4a8.glq";
    uint32_t num_layers = kNumLayers;
    GlqFormat attn_fmt = GlqFormat::BFP8_STRIP;
    GlqFormat mlp_fmt = GlqFormat::BFP4_STRIP;
    GlqFormat lmhead_fmt = GlqFormat::BFP8_STRIP;
    uint32_t threads = std::max(1u, std::thread::hardware_concurrency());

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (std::strcmp(argv[i], "--hf-dir") == 0 && i + 1 < argc) {
            hf_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            num_layers = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--attn-fmt") == 0 && i + 1 < argc) {
            attn_fmt = parse_fmt(argv[++i]);
        } else if (std::strcmp(argv[i], "--mlp-fmt") == 0 && i + 1 < argc) {
            mlp_fmt = parse_fmt(argv[++i]);
        } else if (std::strcmp(argv[i], "--lmhead-fmt") == 0 && i + 1 < argc) {
            lmhead_fmt = parse_fmt(argv[++i]);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = uint32_t(std::strtoul(argv[++i], nullptr, 10));
        }
    }

    try {
        if (mode == "dflash") {
            write_dflash_glq(hf_dir, out_path, attn_fmt, mlp_fmt, threads);
        } else {
            write_glq(hf_dir, out_path, num_layers, attn_fmt, mlp_fmt, lmhead_fmt, threads);
        }
        return 0;
    } catch (const std::exception &ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 1;
    }
}
