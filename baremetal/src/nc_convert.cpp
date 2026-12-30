// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "nc_convert.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "../third_party/yyjson/yyjson.h"

namespace nc {
namespace {

struct StTensorInfo {
    uint32_t shard_idx = 0u;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t data_off = 0u; // offset from start of shard file
    uint64_t nbytes = 0u;
};

struct MappedShard {
    std::string path;
    int fd = -1;
    void *base = nullptr;
    size_t size = 0u;
    uint64_t data_base = 0u;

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
            throw std::runtime_error("Short pwrite while writing TTQ");
        }
        done += size_t(w);
    }
}

void advise_release_mmap(const MappedShard &sh, uint64_t off, uint64_t nbytes) {
    if (nbytes < (256u << 10)) {
        return;
    }
    const uint64_t pg = 4096u;
    const uint64_t start = align_up(off, pg);
    const uint64_t end = (off + nbytes) & ~(pg - 1u);
    if (end > start) {
        ::madvise((uint8_t *)sh.base + start, size_t(end - start), MADV_DONTNEED);
    }
}

bool starts_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(0u, p.size()) == p;
}

bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}

// Parse block index from "layers.{sub}...." using block table.
uint32_t block_idx_for_name(std::string_view name, const std::array<uint32_t, kNumSublayers> &sub_to_block) {
    if (starts_with(name, "mtp_")) {
        return kNumBlocks; // MTP layer index = 40
    }
    if (!starts_with(name, "layers.")) {
        return 0xFFFFFFFFu;
    }
    size_t pos = 7u;
    uint32_t sub = 0u;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        sub = sub * 10u + uint32_t(name[pos] - '0');
        ++pos;
    }
    if (sub >= kNumSublayers) {
        return 0xFFFFFFFFu;
    }
    return sub_to_block[sub];
}

bool is_wanted_tensor(std::string_view name, ConvertMode mode) {
    if (name.find("qscale") != std::string_view::npos) {
        return false;
    }
    if (ends_with(name, ".weight_scale")) {
        return false; // Consumed alongside paired MXFP4 weight tensor
    }
    if (mode == ConvertMode::MtpSidecar) {
        return starts_with(name, "mtp_");
    }
    if (mode == ConvertMode::DraftLmHead) {
        return name == "output.weight";
    }
    // --- S6_VISION ---
    if (mode == ConvertMode::VisionSidecar) {
        return starts_with(name, "vision_encoder.") || name == "pre_mm_projector_norm.weight" ||
               name == "patch_merger.merging_layer.weight" || starts_with(name, "vision_language_adapter.");
    }
    // --- /S6_VISION ---
    if (starts_with(name, "mtp_") || starts_with(name, "vision_") || starts_with(name, "patch_merger.") ||
        starts_with(name, "pre_mm_projector_norm.")) {
        return false;
    }
    return starts_with(name, "layers.") || name == "tok_embeddings.weight" || name == "output.weight" ||
           name == "norm.weight" || name == "wide_residual_readout.read_logit";
}

bool is_tiny_bf16_matrix(std::string_view name) {
    return ends_with(name, ".w_decay.weight") || ends_with(name, ".w_beta.weight") ||
           ends_with(name, ".weights_proj.weight");
}

bool is_conv1d_weight(std::string_view name) {
    return ends_with(name, "_conv1d.weight");
}

bool is_expert_weight(std::string_view name) {
    return name.find(".experts.") != std::string_view::npos && ends_with(name, ".weight");
}

struct ConvertTask {
    TtqEntry entry{};
    StTensorInfo src{};
    bool has_scale = false;
    StTensorInfo scale_src{};
};

void convert_bf16_matrix_to_strip(const uint16_t *src_bf16, uint32_t rows, uint32_t cols, TtqFormat fmt,
                                  uint8_t *dst_buf) {
    const uint32_t num_strips = (rows + 15u) >> 4;
    const uint32_t sb = strip_bytes_for_cols(cols, fmt);
    std::vector<float> rows16(size_t(16u) * cols, 0.0f);
    for (uint32_t s = 0u; s < num_strips; ++s) {
        const uint32_t r0 = s * 16u;
        const uint32_t rn = std::min(16u, rows - r0);
        for (uint32_t r = 0u; r < rn; ++r) {
            const uint16_t *sr = src_bf16 + size_t(r0 + r) * cols;
            float *dr = rows16.data() + size_t(r) * cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                dr[c] = bf16_to_fp32(sr[c]);
            }
        }
        if (rn < 16u) {
            std::memset(rows16.data() + size_t(rn) * cols, 0, size_t(16u - rn) * cols * sizeof(float));
        }
        if (fmt == TtqFormat::BFP4_STRIP) {
            pack_bfp4_strip_chunked(rows16.data(), cols, dst_buf + size_t(s) * sb);
        } else {
            pack_bfp8_strip_chunked(rows16.data(), cols, dst_buf + size_t(s) * sb);
        }
    }
}

void convert_mxfp4_matrix_to_strip(const uint8_t *src_u8, const uint8_t *src_sc, uint32_t rows, uint32_t cols,
                                   TtqFormat fmt, uint8_t *dst_buf) {
    static constexpr float kE2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    const uint32_t num_strips = rows >> 4; // Expert rows (4096 or 768) are always multiples of 16
    const uint32_t sb = strip_bytes_for_cols(cols, fmt);
    const uint32_t packed_stride = cols >> 1;
    const uint32_t scale_stride = cols >> 5;

    if (fmt == TtqFormat::BFP8_STRIP) {
        for (uint32_t s = 0u; s < num_strips; ++s) {
            pack_mxfp4_to_bfp8_strip_chunked(src_u8 + size_t(s * 16u) * packed_stride,
                                             src_sc + size_t(s * 16u) * scale_stride, cols, dst_buf + size_t(s) * sb);
        }
        return;
    }

    // BFP4 path (for Stage 4 sweeps)
    std::vector<float> rows16(size_t(16u) * cols);
    for (uint32_t s = 0u; s < num_strips; ++s) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            const uint8_t *pb = src_u8 + size_t(s * 16u + r) * packed_stride;
            const uint8_t *sc = src_sc + size_t(s * 16u + r) * scale_stride;
            float *dr = rows16.data() + size_t(r) * cols;
            for (uint32_t blk = 0u; blk < scale_stride; ++blk) {
                const float sf = std::bit_cast<float>(uint32_t(sc[blk]) << 23);
                const uint8_t *p = pb + size_t(blk) * 16u;
                float *d = dr + size_t(blk) * 32u;
                for (uint32_t b = 0u; b < 16u; ++b) {
                    d[2u * b] = kE2m1[p[b] & 0x0Fu] * sf;
                    d[2u * b + 1u] = kE2m1[p[b] >> 4] * sf;
                }
            }
        }
        pack_bfp4_strip_chunked(rows16.data(), cols, dst_buf + size_t(s) * sb);
    }
}

void parse_shard_header(const MappedShard &sh, uint32_t shard_idx,
                        std::unordered_map<std::string, StTensorInfo> &all_tensors) {
    if (sh.size < 8u) {
        throw std::runtime_error("Safetensors shard too small: " + sh.path);
    }
    uint64_t hdr_len = 0u;
    std::memcpy(&hdr_len, sh.base, 8u);
    if (8u + hdr_len > sh.size) {
        throw std::runtime_error("Corrupt safetensors header length in " + sh.path);
    }
    yyjson_doc *doc = yyjson_read((const char *)sh.base + 8u, size_t(hdr_len), 0);
    if (doc == nullptr) {
        throw std::runtime_error("Failed to parse safetensors JSON header in " + sh.path);
    }
    yyjson_val *root = yyjson_doc_get_root(doc);
    yyjson_obj_iter it = yyjson_obj_iter_with(root);
    yyjson_val *key = nullptr;
    while ((key = yyjson_obj_iter_next(&it)) != nullptr) {
        const char *kstr = yyjson_get_str(key);
        if (kstr == nullptr || std::strcmp(kstr, "__metadata__") == 0) {
            continue;
        }
        yyjson_val *val = yyjson_obj_iter_get_val(key);
        yyjson_val *vdtype = yyjson_obj_get(val, "dtype");
        yyjson_val *vshape = yyjson_obj_get(val, "shape");
        yyjson_val *voffs = yyjson_obj_get(val, "data_offsets");
        if (vdtype == nullptr || vshape == nullptr || voffs == nullptr) {
            continue;
        }
        StTensorInfo info{};
        info.shard_idx = shard_idx;
        info.dtype = yyjson_get_str(vdtype);
        yyjson_arr_iter sit = yyjson_arr_iter_with(vshape);
        yyjson_val *sv = nullptr;
        while ((sv = yyjson_arr_iter_next(&sit)) != nullptr) {
            info.shape.push_back(yyjson_get_uint(sv));
        }
        const uint64_t off0 = yyjson_get_uint(yyjson_arr_get(voffs, 0u));
        const uint64_t off1 = yyjson_get_uint(yyjson_arr_get(voffs, 1u));
        info.data_off = 8u + hdr_len + off0;
        info.nbytes = off1 - off0;
        all_tensors.emplace(kstr, std::move(info));
    }
    yyjson_doc_free(doc);
}

} // namespace

void convert_hf_to_ttq(const ConvertOptions &opts) {
    const auto t_start = std::chrono::steady_clock::now();

    // 1. Read consolidated.safetensors.index.json to discover shard files
    const std::string idx_path = opts.hf_dir + "/consolidated.safetensors.index.json";
    std::ifstream ifs(idx_path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Cannot open " + idx_path);
    }
    std::string idx_json((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    yyjson_doc *idx_doc = yyjson_read(idx_json.data(), idx_json.size(), 0);
    if (idx_doc == nullptr) {
        throw std::runtime_error("Failed to parse " + idx_path);
    }
    yyjson_val *wm = yyjson_obj_get(yyjson_doc_get_root(idx_doc), "weight_map");
    if (wm == nullptr) {
        yyjson_doc_free(idx_doc);
        throw std::runtime_error("Missing weight_map in " + idx_path);
    }
    std::vector<std::string> shard_names;
    {
        yyjson_obj_iter it = yyjson_obj_iter_with(wm);
        yyjson_val *k = nullptr;
        while ((k = yyjson_obj_iter_next(&it)) != nullptr) {
            const char *fn = yyjson_get_str(yyjson_obj_iter_get_val(k));
            if (fn != nullptr) {
                shard_names.emplace_back(fn);
            }
        }
        std::sort(shard_names.begin(), shard_names.end());
        shard_names.erase(std::unique(shard_names.begin(), shard_names.end()), shard_names.end());
    }
    yyjson_doc_free(idx_doc);

    // 2. mmap all shards and parse their safetensors headers
    std::vector<MappedShard> shards(shard_names.size());
    std::unordered_map<std::string, StTensorInfo> st_map;
    st_map.reserve(70000u);
    for (size_t i = 0; i < shard_names.size(); ++i) {
        shards[i].path = opts.hf_dir + "/" + shard_names[i];
        shards[i].fd = ::open(shards[i].path.c_str(), O_RDONLY);
        if (shards[i].fd < 0) {
            throw std::runtime_error("Failed to open shard: " + shards[i].path);
        }
        struct stat st{};
        if (::fstat(shards[i].fd, &st) != 0) {
            throw std::runtime_error("Failed to stat shard: " + shards[i].path);
        }
        shards[i].size = size_t(st.st_size);
        shards[i].base = ::mmap(nullptr, shards[i].size, PROT_READ, MAP_PRIVATE, shards[i].fd, 0);
        if (shards[i].base == MAP_FAILED) {
            throw std::runtime_error("Failed to mmap shard: " + shards[i].path);
        }
        parse_shard_header(shards[i], uint32_t(i), st_map);
    }

    // 3. Build sublayer -> block_idx map and plan every output TTQ tensor entry
    const auto blocks = parse_blocks();
    std::array<uint32_t, kNumSublayers> sub_to_block{};
    sub_to_block.fill(0xFFFFFFFFu);
    for (const auto &b : blocks) {
        sub_to_block[b.mixer_sub] = b.block_idx;
        if (b.ffn_sub < kNumSublayers) {
            sub_to_block[b.ffn_sub] = b.block_idx;
        }
    }

    std::vector<std::string> wanted_names;
    wanted_names.reserve(32000u);
    for (const auto &kv : st_map) {
        if (is_wanted_tensor(kv.first, opts.mode)) {
            wanted_names.push_back(kv.first);
        }
    }
    // Sort by (shard_idx, data_off) for sequential NVMe read access!
    std::sort(wanted_names.begin(), wanted_names.end(), [&](const std::string &a, const std::string &b) {
        const auto &ia = st_map.at(a);
        const auto &ib = st_map.at(b);
        if (ia.shard_idx != ib.shard_idx) {
            return ia.shard_idx < ib.shard_idx;
        }
        return ia.data_off < ib.data_off;
    });

    const uint64_t table_offset = align_up(sizeof(TtqHeader), 64u);
    const uint64_t data_offset = align_up(table_offset + uint64_t(wanted_names.size()) * sizeof(TtqEntry), 4096u);
    uint64_t cursor = data_offset;

    std::vector<ConvertTask> tasks;
    tasks.reserve(wanted_names.size());
    uint64_t bytes_emb = 0u, bytes_lmh = 0u, bytes_dense = 0u, bytes_exp = 0u, bytes_small = 0u;

    for (const auto &name : wanted_names) {
        const auto &info = st_map.at(name);
        ConvertTask task{};
        task.src = info;
        if (name.size() >= sizeof(task.entry.name)) {
            throw std::runtime_error("Tensor name exceeds 87 chars: " + name);
        }
        std::memcpy(task.entry.name, name.data(), name.size() + 1u);
        task.entry.block_idx = block_idx_for_name(name, sub_to_block);
        task.entry.flags = 0u;

        if (name == "tok_embeddings.weight") {
            task.entry.format = uint32_t(TtqFormat::BF16);
            task.entry.rows = uint32_t(info.shape[0]);
            task.entry.cols = uint32_t(info.shape[1]);
            task.entry.padded_rows = task.entry.rows;
            task.entry.size_bytes = uint64_t(task.entry.rows) * task.entry.cols * 2u;
            cursor = align_up(cursor, 4096u);
            bytes_emb += task.entry.size_bytes;
        // --- S6_VISION ---
        } else if (name == "vision_encoder.patch_conv.weight") {
            task.entry.format = uint32_t(TtqFormat::BF16);
            task.entry.rows = uint32_t(info.shape[0]);
            uint64_t flat_cols = 1u;
            for (size_t di = 1u; di < info.shape.size(); ++di) {
                flat_cols *= info.shape[di];
            }
            task.entry.cols = uint32_t(flat_cols);
            task.entry.padded_rows = task.entry.rows;
            task.entry.size_bytes = uint64_t(task.entry.rows) * task.entry.cols * 2u;
            cursor = align_up(cursor, 4096u);
            bytes_dense += task.entry.size_bytes;
        } else if (name == "patch_merger.merging_layer.weight") {
            task.entry.format = uint32_t(TtqFormat::BF16);
            task.entry.rows = uint32_t(info.shape[0]);
            task.entry.cols = uint32_t(info.shape[1]);
            task.entry.padded_rows = task.entry.rows;
            task.entry.size_bytes = uint64_t(task.entry.rows) * task.entry.cols * 2u;
            cursor = align_up(cursor, 4096u);
            bytes_dense += task.entry.size_bytes;
        // --- /S6_VISION ---
        } else if (info.shape.size() == 1u) {
            task.entry.format = uint32_t(TtqFormat::F32);
            task.entry.rows = uint32_t(info.shape[0]);
            task.entry.cols = 1u;
            task.entry.padded_rows = task.entry.rows;
            task.entry.size_bytes = uint64_t(task.entry.rows) * sizeof(float);
            cursor = align_up(cursor, 64u);
            bytes_small += task.entry.size_bytes;
        } else if (is_conv1d_weight(name)) {
            task.entry.format = uint32_t(TtqFormat::F32);
            task.entry.rows = uint32_t(info.shape[0]);
            task.entry.cols = uint32_t(info.shape[1]);
            task.entry.padded_rows = task.entry.rows;
            task.entry.size_bytes = uint64_t(task.entry.rows) * task.entry.cols * sizeof(float);
            cursor = align_up(cursor, 64u);
            bytes_small += task.entry.size_bytes;
        } else if (is_tiny_bf16_matrix(name)) {
            task.entry.format = uint32_t(TtqFormat::BF16);
            task.entry.rows = uint32_t(info.shape[0]);
            task.entry.cols = uint32_t(info.shape[1]);
            task.entry.padded_rows = task.entry.rows;
            task.entry.size_bytes = uint64_t(task.entry.rows) * task.entry.cols * 2u;
            cursor = align_up(cursor, 64u);
            bytes_small += task.entry.size_bytes;
        } else if (is_expert_weight(name)) {
            if (info.dtype != "U8") {
                throw std::runtime_error("Expected U8 MXFP4 expert weight: " + name);
            }
            const std::string sc_name = name + "_scale";
            const auto sc_it = st_map.find(sc_name);
            if (sc_it == st_map.end()) {
                throw std::runtime_error("Missing scale tensor for " + name);
            }
            const bool is_w1 = ends_with(name, ".w1.weight");
            const uint32_t ovr = is_w1 ? opts.exp_w1_fmt : opts.exp_w2_fmt;
            const TtqFormat efmt = (ovr != 0u) ? TtqFormat(ovr) : opts.expert_fmt;
            task.has_scale = true;
            task.scale_src = sc_it->second;
            task.entry.format = uint32_t(efmt);
            task.entry.rows = uint32_t(info.shape[0]);
            task.entry.cols = uint32_t(info.shape[1] * 2u); // 2 E2M1 nibbles per U8 byte
            task.entry.padded_rows = uint32_t(align_up(task.entry.rows, 16u));
            const uint32_t sb = strip_bytes_for_cols(task.entry.cols, efmt);
            task.entry.size_bytes = uint64_t(task.entry.padded_rows >> 4) * sb;
            cursor = align_up(cursor, 4096u);
            bytes_exp += task.entry.size_bytes;
        } else {
            // 2D dense matrix (BF16 in HF -> BFP8_STRIP or BFP4_STRIP)
            const bool is_lmh = (name == "output.weight");
            const bool is_router = ends_with(name, ".gate.weight");
            TtqFormat fmt = opts.dense_fmt;
            if (is_lmh) {
                fmt = opts.lmhead_fmt;
            } else if (is_router) {
                fmt = TtqFormat::BFP8_STRIP;
            } else {
                const size_t att_pos = name.find(".attention.");
                if (att_pos != std::string::npos) {
                    const std::string lpref = name.substr(0u, att_pos + 1u);
                    const bool is_gdp = (st_map.find(lpref + "attention.wo_gate.weight") != st_map.end());
                    if (is_gdp) {
                        if (ends_with(name, ".attention.wo.weight")) {
                            if (opts.gdp_wo_fmt != 0u) {
                                fmt = TtqFormat(opts.gdp_wo_fmt);
                            }
                        } else if (opts.gdp_qkv_fmt != 0u) {
                            fmt = TtqFormat(opts.gdp_qkv_fmt);
                        }
                    } else if (opts.dsa_fmt != 0u) {
                        fmt = TtqFormat(opts.dsa_fmt);
                    }
                } else if (name.find(".ffn.ffn.") != std::string::npos) {
                    if (opts.dense_ffn_fmt != 0u) {
                        fmt = TtqFormat(opts.dense_ffn_fmt);
                    }
                } else if (name.find(".shared_experts.") != std::string::npos) {
                    if (opts.shared_ffn_fmt != 0u) {
                        fmt = TtqFormat(opts.shared_ffn_fmt);
                    }
                } else if (name.find(".routed_expert_down_proj.") != std::string::npos ||
                           name.find(".routed_expert_up_proj.") != std::string::npos) {
                    if (opts.latent_fmt != 0u) {
                        fmt = TtqFormat(opts.latent_fmt);
                    }
                }
            }
            task.entry.format = uint32_t(fmt);
            task.entry.rows = uint32_t(info.shape[0]);
            task.entry.cols = uint32_t(info.shape[1]);
            task.entry.padded_rows = uint32_t(align_up(task.entry.rows, 16u));
            const uint32_t sb = strip_bytes_for_cols(task.entry.cols, fmt);
            task.entry.size_bytes = uint64_t(task.entry.padded_rows >> 4) * sb;
            cursor = align_up(cursor, 4096u);
            if (is_lmh) {
                bytes_lmh += task.entry.size_bytes;
            } else {
                bytes_dense += task.entry.size_bytes;
            }
        }
        task.entry.offset = cursor;
        cursor += task.entry.size_bytes;
        tasks.push_back(std::move(task));
    }
    const uint64_t total_bytes = align_up(cursor, 4096u);

    std::printf("convert: %zu text tensors across %zu shards -> %s (%.2f GiB)\n", tasks.size(), shards.size(),
                opts.out_path.c_str(), double(total_bytes) / double(1ull << 30));
    std::printf("  experts=%.2f GiB, dense=%.2f GiB, lm_head=%.2f GiB, tok_emb=%.2f GiB, small=%.1f MiB\n",
                double(bytes_exp) / double(1ull << 30), double(bytes_dense) / double(1ull << 30),
                double(bytes_lmh) / double(1ull << 30), double(bytes_emb) / double(1ull << 30),
                double(bytes_small) / double(1ull << 20));
    std::fflush(stdout);

    // 4. Open output file and pre-allocate final size
    const int out_fd = ::open(opts.out_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        throw std::runtime_error("Failed to create output TTQ file: " + opts.out_path);
    }
    if (::ftruncate(out_fd, off_t(total_bytes)) != 0) {
        ::close(out_fd);
        throw std::runtime_error("Failed to ftruncate output TTQ file");
    }

    // 5. Parallel single-pass streaming conversion with MADV_DONTNEED + POSIX_FADV_DONTNEED
    const uint32_t n_threads = std::max(1u, std::min(opts.threads, 32u));
    std::atomic<size_t> next_idx{0u};
    std::atomic<uint64_t> bytes_written{0u};
    std::atomic<size_t> done_cnt{0u};
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;

    auto worker = [&]() {
        std::vector<uint8_t> buf;
        buf.reserve(4u << 20);
        try {
            while (true) {
                const size_t i = next_idx.fetch_add(1u, std::memory_order_relaxed);
                if (i >= tasks.size()) {
                    break;
                }
                const auto &t = tasks[i];
                const auto &sh = shards[t.src.shard_idx];
                const uint8_t *src_ptr = (const uint8_t *)sh.base + t.src.data_off;

                if (t.entry.format == uint32_t(TtqFormat::BF16)) {
                    // Direct streaming write in 16 MiB slices (so tok_embeddings doesn't allocate 1.6 GiB!)
                    constexpr size_t kChunk = 16u << 20;
                    for (size_t off = 0u; off < t.entry.size_bytes; off += kChunk) {
                        const size_t sz = std::min(kChunk, size_t(t.entry.size_bytes - off));
                        pwrite_exact(out_fd, t.entry.offset + off, src_ptr + off, sz);
                        ::posix_fadvise(out_fd, off_t(t.entry.offset + off), off_t(sz), POSIX_FADV_DONTNEED);
                        advise_release_mmap(sh, t.src.data_off + off, sz);
                    }
                } else if (t.entry.format == uint32_t(TtqFormat::F32)) {
                    const size_t n_elem = size_t(t.entry.rows) * t.entry.cols;
                    buf.resize(n_elem * sizeof(float));
                    auto *dst_f = (float *)buf.data();
                    if (t.src.dtype == "F32") {
                        std::memcpy(dst_f, src_ptr, n_elem * sizeof(float));
                    } else if (t.src.dtype == "BF16") {
                        const auto *sb = (const uint16_t *)src_ptr;
                        for (size_t e = 0u; e < n_elem; ++e) {
                            dst_f[e] = bf16_to_fp32(sb[e]);
                        }
                    } else {
                        throw std::runtime_error("Unsupported small tensor dtype " + t.src.dtype + " for " +
                                                 t.entry.name);
                    }
                    pwrite_exact(out_fd, t.entry.offset, buf.data(), buf.size());
                    advise_release_mmap(sh, t.src.data_off, t.src.nbytes);
                } else if (t.has_scale) {
                    const auto &sc_sh = shards[t.scale_src.shard_idx];
                    const uint8_t *sc_ptr = (const uint8_t *)sc_sh.base + t.scale_src.data_off;
                    buf.resize(size_t(t.entry.size_bytes));
                    convert_mxfp4_matrix_to_strip(src_ptr, sc_ptr, t.entry.rows, t.entry.cols,
                                                  TtqFormat(t.entry.format), buf.data());
                    pwrite_exact(out_fd, t.entry.offset, buf.data(), buf.size());
                    ::posix_fadvise(out_fd, off_t(t.entry.offset), off_t(buf.size()), POSIX_FADV_DONTNEED);
                    advise_release_mmap(sh, t.src.data_off, t.src.nbytes);
                    advise_release_mmap(sc_sh, t.scale_src.data_off, t.scale_src.nbytes);
                } else {
                    // Large BF16 matrix -> BFP8/BFP4 strips in 1024-row (64-strip) streaming chunks so output.weight
                    // (855 MB) uses only ~3.3 MB RAM per thread!
                    const TtqFormat fmt = TtqFormat(t.entry.format);
                    const uint32_t sb = strip_bytes_for_cols(t.entry.cols, fmt);
                    constexpr uint32_t kRowBlock = 1024u;
                    for (uint32_t r0 = 0u; r0 < t.entry.rows; r0 += kRowBlock) {
                        const uint32_t rn = std::min(kRowBlock, t.entry.rows - r0);
                        const uint32_t ns = (rn + 15u) >> 4;
                        buf.resize(size_t(ns) * sb);
                        convert_bf16_matrix_to_strip((const uint16_t *)src_ptr + size_t(r0) * t.entry.cols, rn,
                                                     t.entry.cols, fmt, buf.data());
                        const uint64_t dst_off = t.entry.offset + uint64_t(r0 >> 4) * sb;
                        pwrite_exact(out_fd, dst_off, buf.data(), buf.size());
                        ::posix_fadvise(out_fd, off_t(dst_off), off_t(buf.size()), POSIX_FADV_DONTNEED);
                        advise_release_mmap(sh, t.src.data_off + uint64_t(r0) * t.entry.cols * 2u,
                                            uint64_t(rn) * t.entry.cols * 2u);
                    }
                }

                bytes_written.fetch_add(t.entry.size_bytes, std::memory_order_relaxed);
                const size_t d = done_cnt.fetch_add(1u, std::memory_order_relaxed) + 1u;
                if (d % 4000u == 0u || d == tasks.size()) {
                    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    const double gb = double(bytes_written.load(std::memory_order_relaxed)) / double(1ull << 30);
                    struct rusage ru{};
                    ::getrusage(RUSAGE_SELF, &ru);
                    std::printf("  progress: %zu/%zu tensors (%.2f GiB, %.2f GiB/s, peak RSS %.1f MiB)\n", d,
                                tasks.size(), gb, gb / std::max(dt, 1e-6), double(ru.ru_maxrss) / 1024.0);
                    std::fflush(stdout);
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!first_err) {
                first_err = std::current_exception();
            }
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (uint32_t th = 0u; th < n_threads; ++th) {
        pool.emplace_back(worker);
    }
    for (auto &th : pool) {
        th.join();
    }
    if (first_err) {
        ::close(out_fd);
        std::rethrow_exception(first_err);
    }

    // 6. Write header and descriptor table
    TtqHeader hdr{};
    hdr.magic = kTtqMagic;
    hdr.version = kTtqVersion;
    hdr.num_tensors = uint32_t(tasks.size());
    hdr.num_blocks = kNumBlocks;
    hdr.dim = kDim;
    hdr.vocab_size = kVocabSize;
    hdr.num_experts = kNumExperts;
    hdr.expert_fmt = uint32_t(opts.expert_fmt);
    hdr.dense_fmt = uint32_t(opts.dense_fmt);
    hdr.lmhead_fmt = uint32_t(opts.lmhead_fmt);
    hdr.table_offset = table_offset;
    hdr.data_offset = data_offset;
    hdr.total_bytes = total_bytes;

    std::vector<TtqEntry> table(tasks.size());
    for (size_t i = 0; i < tasks.size(); ++i) {
        table[i] = tasks[i].entry;
    }
    pwrite_exact(out_fd, 0u, &hdr, sizeof(hdr));
    pwrite_exact(out_fd, table_offset, table.data(), table.size() * sizeof(TtqEntry));
    ::fsync(out_fd);
    ::close(out_fd);

    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    struct rusage ru{};
    ::getrusage(RUSAGE_SELF, &ru);
    std::printf("convert: DONE in %.2fs (%.2f GiB/s), peak host RSS = %.1f MiB\n", elapsed,
                double(total_bytes) / double(1ull << 30) / std::max(elapsed, 1e-6), double(ru.ru_maxrss) / 1024.0);

    // 7. Spot-check round-trip accuracy on a real MXFP4 expert and a real BF16 dense matrix!
    // --- S6_VISION ---
    if (opts.verify_spotcheck && opts.mode == ConvertMode::VisionSidecar &&
        opts.dense_fmt == TtqFormat::BFP8_STRIP) {
        TtqReader rd(opts.out_path);
        const auto &pe = rd.find("vision_encoder.patch_conv.weight");
        if (pe.rows != 2048u || pe.cols != 588u || pe.format != uint32_t(TtqFormat::BF16)) {
            throw std::runtime_error("Vision TTQ patch_conv shape/format mismatch!");
        }
        const std::string wq_name = "vision_encoder.transformer.layers.0.attention.wq.weight";
        const auto &we = rd.find(wq_name);
        const uint32_t wsb = strip_bytes_for_cols(we.cols, TtqFormat::BFP8_STRIP);
        std::vector<uint8_t> wstrip(wsb);
        rd.read_slice(we, 0u, wstrip.data(), wsb, false);
        const auto &wsi = st_map.at(wq_name);
        const auto *raw_w = (const uint16_t *)((const uint8_t *)shards[wsi.shard_idx].base + wsi.data_off);
        std::vector<float> wunp(we.cols);
        double err2 = 0.0, ref2 = 0.0;
        for (uint32_t r = 0u; r < 16u; ++r) {
            unpack_bfp8_strip_row(wstrip.data(), we.cols, r, wunp.data());
            for (uint32_t c = 0u; c < we.cols; ++c) {
                const double ref = double(bf16_to_fp32(raw_w[size_t(r) * we.cols + c]));
                const double d = double(wunp[c]) - ref;
                err2 += d * d;
                ref2 += ref * ref;
            }
        }
        const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-30));
        std::printf("verify (vision): %zu tensors, patch_conv=%ux%u BF16, wq BFP8 rel_rms=%.6f\n", tasks.size(),
                    pe.rows, pe.cols, rel_rms);
        if (tasks.size() != 276u || rel_rms > 0.02) {
            throw std::runtime_error("Vision TTQ conversion verification failed!");
        }
    } else
    // --- /S6_VISION ---
    if (opts.verify_spotcheck && opts.mode != ConvertMode::DraftLmHead &&
        opts.expert_fmt == TtqFormat::BFP8_STRIP && opts.dense_fmt == TtqFormat::BFP8_STRIP) {
        static constexpr float kE2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        TtqReader rd(opts.out_path);
        const std::string exp_name = (opts.mode == ConvertMode::MtpSidecar) ? "mtp_layers.0.experts.0.w1.weight"
                                                                             : "layers.5.experts.0.w1.weight";
        const auto &ee = rd.find(exp_name);
        const uint32_t sb = strip_bytes_for_cols(ee.cols, TtqFormat::BFP8_STRIP);
        std::vector<uint8_t> strip(sb);
        rd.read_slice(ee, 0u, strip.data(), sb, false);
        const auto &si = st_map.at(exp_name);
        const auto &sc = st_map.at(exp_name + "_scale");
        const uint8_t *raw_p = (const uint8_t *)shards[si.shard_idx].base + si.data_off;
        const uint8_t *raw_s = (const uint8_t *)shards[sc.shard_idx].base + sc.data_off;
        std::vector<float> unpacked(ee.cols);
        double max_abs = 0.0;
        for (uint32_t r = 0u; r < 16u; ++r) {
            unpack_bfp8_strip_row(strip.data(), ee.cols, r, unpacked.data());
            for (uint32_t c = 0u; c < ee.cols; ++c) {
                const uint8_t b = raw_p[size_t(r) * (ee.cols >> 1) + (c >> 1)];
                const uint8_t nib = (c & 1u) ? (b >> 4) : (b & 0x0Fu);
                const float sf = std::bit_cast<float>(uint32_t(raw_s[size_t(r) * (ee.cols >> 5) + (c >> 5)]) << 23);
                const float ref = kE2m1[nib] * sf;
                max_abs = std::max(max_abs, std::fabs(double(unpacked[c]) - double(ref)));
            }
        }
        const std::string wq_name = (opts.mode == ConvertMode::MtpSidecar) ? "mtp_layers.0.attention.wq.weight"
                                                                            : "layers.0.attention.wq.weight";
        const auto &we = rd.find(wq_name);
        const uint32_t wsb = strip_bytes_for_cols(we.cols, TtqFormat::BFP8_STRIP);
        std::vector<uint8_t> wstrip(wsb);
        rd.read_slice(we, 0u, wstrip.data(), wsb, false);
        const auto &wsi = st_map.at(wq_name);
        const auto *raw_w = (const uint16_t *)((const uint8_t *)shards[wsi.shard_idx].base + wsi.data_off);
        std::vector<float> wunp(we.cols);
        double err2 = 0.0, ref2 = 0.0;
        for (uint32_t r = 0u; r < 16u; ++r) {
            unpack_bfp8_strip_row(wstrip.data(), we.cols, r, wunp.data());
            for (uint32_t c = 0u; c < we.cols; ++c) {
                const double ref = double(bf16_to_fp32(raw_w[size_t(r) * we.cols + c]));
                const double d = double(wunp[c]) - ref;
                err2 += d * d;
                ref2 += ref * ref;
            }
        }
        const double rel_rms = std::sqrt(err2 / std::max(ref2, 1e-30));
        std::printf("verify: MXFP4->BFP8 max_abs=%.8g (exact lossless), BF16->BFP8 wq rel_rms=%.6f\n", max_abs,
                    rel_rms);
        if (max_abs > 0.0 || rel_rms > 0.01) {
            throw std::runtime_error("TTQ conversion verification failed!");
        }
    }
}

} // namespace nc
