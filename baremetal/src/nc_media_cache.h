// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Multimodal Pixtral Image Decoder, Preprocessor, Content-Addressed LRU Vision Embedding Cache,
// and Bounded 4-Thread Host Media Worker Pool for NemoChonk-Nano-95B Serving (`tt-lab nc-serve`).
//   - Uses vendored `stb_image.h` (implementation compiled once in `src/nc_vis_cli.cpp`).
//   - Bit-exact Pixtral preprocessing matching verified Stage 6 `overlay_vision` (`nc_vis_cli.cpp`):
//       white-bg RGBA->RGB, BOX resize to 28-multiple <= 1540, CLIP mean/std normalize, [h_p*w_p, 588] BF16.
//   - Bounded 4-thread host pool ensures 64..256-image bursts NEVER block `/health` or Blackhole decode!
//   - Bounded LRU vision embedding cache (<= 256 MiB host RAM) keeps soak RSS 100% flat.
#pragma once

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wshadow"
#pragma GCC diagnostic ignored "-Wsign-conversion"
#include "../third_party/stb/stb_image.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nc::serve {

struct ImageHash128 {
    uint64_t lo = 0u;
    uint64_t hi = 0u;
    bool operator==(const ImageHash128 &o) const { return lo == o.lo && hi == o.hi; }
};

struct ImageHash128Hasher {
    size_t operator()(const ImageHash128 &h) const noexcept {
        return size_t(h.lo ^ (h.hi * 0x9e3779b97f4a7c15ull));
    }
};

inline ImageHash128 hash_bytes_128(const uint8_t *data, size_t len) {
    // Two independent 64-bit FNV-1a lanes with distinct offsets & avalanche mixing (zero external dep)
    uint64_t h1 = 0xcbf29ce484222325ull;
    uint64_t h2 = 0xaf63dc4c8601ec8cull ^ uint64_t(len);
    for (size_t i = 0u; i < len; ++i) {
        const uint64_t b = data[i];
        h1 ^= b;
        h1 *= 0x100000001b3ull;
        h2 ^= (b + uint64_t(i & 0xFFu));
        h2 *= 0x9e3779b185ebca87ull;
        h2 ^= (h2 >> 31);
    }
    h1 ^= (h1 >> 33);
    h1 *= 0xff51afd7ed558ccdull;
    h1 ^= (h1 >> 33);
    h2 ^= (h2 >> 30);
    h2 *= 0xbf58476d1ce4e5b9ull;
    h2 ^= (h2 >> 27);
    return {h1, h2};
}

inline uint16_t f32_to_bf16_rne_media(float v) {
    uint32_t u = std::bit_cast<uint32_t>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return uint16_t((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

inline bool decode_base64_bytes(std::string_view b64, std::vector<uint8_t> &out) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-2,-2,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-3,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((b64.size() * 3u) / 4u + 4u);
    uint32_t acc = 0u;
    int bits = 0;
    for (unsigned char c : b64) {
        const int8_t v = kDec[c];
        if (v == -2) {
            continue; // whitespace
        }
        if (v == -3) {
            break; // '=' padding
        }
        if (v < 0) {
            return false;
        }
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(uint8_t((acc >> bits) & 0xFFu));
        }
    }
    return !out.empty();
}

struct PreparedImage {
    ImageHash128 hash{};
    uint32_t h_p = 0u;      // patch rows (before 2x2 merge)
    uint32_t w_p = 0u;      // patch cols (before 2x2 merge)
    uint32_t h_toks = 0u;   // merged token rows (= h_p / 2)
    uint32_t w_toks = 0u;   // merged token cols (= w_p / 2)
    // Populated if vision cache miss; cleared once `embeds_bf16` is ready:
    std::vector<uint16_t> patches_bf16; // [h_p * w_p, 588] BF16
    // Shared pointer to encoded [h_toks * w_toks, 3072] BF16 embeddings (non-null on cache hit or after ViT):
    std::shared_ptr<const std::vector<uint16_t>> embeds_bf16;
};

struct CachedVisionEntry {
    uint32_t h_p = 0u;
    uint32_t w_p = 0u;
    uint32_t h_toks = 0u;
    uint32_t w_toks = 0u;
    std::shared_ptr<const std::vector<uint16_t>> embeds_bf16;
};

class VisionEmbedCache {
  public:
    explicit VisionEmbedCache(size_t max_bytes = 256ull * 1024ull * 1024ull, size_t max_entries = 512u)
        : max_bytes_(max_bytes), max_entries_(max_entries) {}

    bool lookup(const ImageHash128 &h, CachedVisionEntry &out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(h);
        if (it == map_.end()) {
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        out = it->second->entry;
        return true;
    }

    void insert(const ImageHash128 &h, const CachedVisionEntry &e) {
        if (!e.embeds_bf16) {
            return;
        }
        const size_t bytes = e.embeds_bf16->size() * sizeof(uint16_t);
        if (bytes > max_bytes_) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(h);
        if (it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second);
            return;
        }
        while ((cur_bytes_ + bytes > max_bytes_ || lru_.size() >= max_entries_) && !lru_.empty()) {
            cur_bytes_ -= lru_.back().bytes;
            map_.erase(lru_.back().hash);
            lru_.pop_back();
        }
        lru_.push_front(Node{h, e, bytes});
        map_[h] = lru_.begin();
        cur_bytes_ += bytes;
    }

  private:
    struct Node {
        ImageHash128 hash;
        CachedVisionEntry entry;
        size_t bytes = 0u;
    };
    size_t max_bytes_;
    size_t max_entries_;
    size_t cur_bytes_ = 0u;
    std::mutex mu_;
    std::list<Node> lru_;
    std::unordered_map<ImageHash128, std::list<Node>::iterator, ImageHash128Hasher> map_;
};

// Decode image URL (`data:image/...;base64,...` or raw base64), compute content hash,
// check `VisionEmbedCache`, and on miss run exact Pixtral BOX resize + CLIP normalization -> [h_p*w_p, 588] BF16!
inline PreparedImage decode_and_prepare_image(std::string_view url, VisionEmbedCache &vcache,
                                              uint32_t max_img_size = 1540u) {
    static constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    static constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    static constexpr size_t kMaxImageRawBytes = 64ull * 1024ull * 1024ull;
    static constexpr size_t kMaxImageB64Bytes = 90ull * 1024ull * 1024ull;
    static constexpr uint64_t kMaxImagePixels = 64ull * 1024ull * 1024ull;

    std::vector<uint8_t> raw_bytes;
    if (url.starts_with("data:")) {
        const size_t comma = url.find(',');
        if (comma == std::string_view::npos) {
            throw std::runtime_error("Malformed data: image URL (missing comma)");
        }
        const std::string_view meta = url.substr(0u, comma);
        const std::string_view payload = url.substr(comma + 1u);
        if (meta.find(";base64") != std::string_view::npos) {
            if (payload.size() > kMaxImageB64Bytes) {
                throw std::runtime_error("data: image base64 payload exceeds 64 MiB limit");
            }
            if (!decode_base64_bytes(payload, raw_bytes)) {
                throw std::runtime_error("Invalid base64 payload in data: image URL");
            }
        } else {
            if (payload.size() > kMaxImageRawBytes) {
                throw std::runtime_error("data: image payload exceeds 64 MiB limit");
            }
            raw_bytes.assign(payload.begin(), payload.end());
        }
    } else if (url.starts_with("file://") || (!url.empty() && url[0] == '/')) {
        throw std::runtime_error("Local filesystem image paths (file:// or /...) are disabled for security; "
                                 "pass a data:image/...;base64 URI");
    } else if (url.starts_with("http://") || url.starts_with("https://")) {
        throw std::runtime_error("Remote HTTP/HTTPS image fetching is disabled; pass a data:image/...;base64 URI");
    } else {
        if (url.size() > kMaxImageB64Bytes) {
            throw std::runtime_error("Raw base64 image payload exceeds 64 MiB limit");
        }
        if (!decode_base64_bytes(url, raw_bytes)) {
            throw std::runtime_error("Unsupported image_url format (expected data:image/...;base64,...)");
        }
    }
    if (raw_bytes.empty() || raw_bytes.size() > kMaxImageRawBytes) {
        throw std::runtime_error("Decoded image payload empty or exceeds 64 MiB limit");
    }

    PreparedImage out{};
    out.hash = hash_bytes_128(raw_bytes.data(), raw_bytes.size());

    // Fast path: exact vision embedding cache hit (skips stbi decode, resize, AND Blackhole ViT!)
    CachedVisionEntry ce{};
    if (vcache.lookup(out.hash, ce)) {
        out.h_p = ce.h_p;
        out.w_p = ce.w_p;
        out.h_toks = ce.h_toks;
        out.w_toks = ce.w_toks;
        out.embeds_bf16 = ce.embeds_bf16;
        return out;
    }

    int iw = 0, ih = 0, ich = 0;
    if (!stbi_info_from_memory(raw_bytes.data(), int(raw_bytes.size()), &iw, &ih, &ich) || iw <= 0 || ih <= 0) {
        throw std::runtime_error("Failed to inspect image header (supported: PNG/JPEG/BMP/GIF/TGA)");
    }
    if (uint64_t(iw) * uint64_t(ih) > kMaxImagePixels) {
        throw std::runtime_error("Image dimensions exceed 64 MP safety limit (" + std::to_string(iw) + "x" +
                                 std::to_string(ih) + ")");
    }
    unsigned char *rgba = stbi_load_from_memory(raw_bytes.data(), int(raw_bytes.size()), &iw, &ih, &ich, 4);
    if (!rgba || iw <= 0 || ih <= 0) {
        if (rgba) {
            stbi_image_free(rgba);
        }
        throw std::runtime_error("Failed to decode image bytes (supported: PNG/JPEG/BMP/GIF/TGA)");
    }
    // White-background RGBA -> RGB composite (exact match to Stage 6 `nc_vis_cli.cpp` & upstream Mistral!)
    const size_t npix = size_t(iw) * size_t(ih);
    std::vector<uint8_t> rgb(npix * 3u);
    for (size_t i = 0u; i < npix; ++i) {
        const uint32_t a = rgba[i * 4u + 3u];
        for (size_t c = 0u; c < 3u; ++c) {
            const uint32_t fg = rgba[i * 4u + c];
            rgb[i * 3u + c] = uint8_t((fg * a + 255u * (255u - a) + 127u) / 255u);
        }
    }
    stbi_image_free(rgba);

    // Exact target (new_w, new_h) multiple of 28 <= max_img_size (1540)
    int rw = iw, rh = ih;
    const double ratio = std::max(double(ih) / double(max_img_size), double(iw) / double(max_img_size));
    if (ratio > 1.0) {
        rw = std::max(int(std::llround(double(iw) / ratio)), 1);
        rh = std::max(int(std::llround(double(ih) / ratio)), 1);
    }
    const int new_w = ((rw - 1) / 28 + 1) * 28;
    const int new_h = ((rh - 1) / 28 + 1) * 28;

    std::vector<uint8_t> resized;
    const uint8_t *img_ptr = rgb.data();
    if (iw != new_w || ih != new_h) {
        resized.resize(size_t(new_w) * size_t(new_h) * 3u);
        const double sx = double(iw) / double(new_w);
        const double sy = double(ih) / double(new_h);
        for (int y = 0; y < new_h; ++y) {
            const double y0 = y * sy, y1 = (y + 1) * sy;
            const int iy0 = std::max(0, int(std::floor(y0)));
            const int iy1 = std::min(ih, int(std::ceil(y1)));
            for (int x = 0; x < new_w; ++x) {
                const double x0 = x * sx, x1 = (x + 1) * sx;
                const int ix0 = std::max(0, int(std::floor(x0)));
                const int ix1 = std::min(iw, int(std::ceil(x1)));
                double acc[3] = {0.0, 0.0, 0.0};
                double wsum = 0.0;
                for (int syi = iy0; syi < iy1; ++syi) {
                    const double wy = std::min(y1, double(syi + 1)) - std::max(y0, double(syi));
                    for (int sxi = ix0; sxi < ix1; ++sxi) {
                        const double wx = std::min(x1, double(sxi + 1)) - std::max(x0, double(sxi));
                        const double w = wx * wy;
                        const size_t idx = (size_t(syi) * size_t(iw) + size_t(sxi)) * 3u;
                        acc[0] += w * rgb[idx + 0u];
                        acc[1] += w * rgb[idx + 1u];
                        acc[2] += w * rgb[idx + 2u];
                        wsum += w;
                    }
                }
                const size_t oidx = (size_t(y) * size_t(new_w) + size_t(x)) * 3u;
                const double inv_w = (wsum > 0.0) ? (1.0 / wsum) : 0.0;
                for (int c = 0; c < 3; ++c) {
                    resized[oidx + size_t(c)] = uint8_t(std::clamp(int(std::llround(acc[c] * inv_w)), 0, 255));
                }
            }
        }
        img_ptr = resized.data();
    }

    out.h_p = uint32_t(new_h / 14);
    out.w_p = uint32_t(new_w / 14);
    out.h_toks = out.h_p / 2u;
    out.w_toks = out.w_p / 2u;
    out.patches_bf16.resize(size_t(out.h_p) * size_t(out.w_p) * 588u);
    for (uint32_t pr = 0u; pr < out.h_p; ++pr) {
        for (uint32_t pc = 0u; pc < out.w_p; ++pc) {
            uint16_t *dst = out.patches_bf16.data() + size_t(pr * out.w_p + pc) * 588u;
            for (uint32_t c = 0u; c < 3u; ++c) {
                for (uint32_t py = 0u; py < 14u; ++py) {
                    for (uint32_t px = 0u; px < 14u; ++px) {
                        const size_t pix =
                            (size_t(pr * 14u + py) * size_t(new_w) + size_t(pc * 14u + px)) * 3u + size_t(c);
                        const float v = (float(img_ptr[pix]) / 255.0f - kMean[c]) / kStd[c];
                        dst[(c * 14u + py) * 14u + px] = f32_to_bf16_rne_media(v);
                    }
                }
            }
        }
    }
    return out;
}

// Bounded host worker thread pool (default 4 threads) for asynchronous cold image decode/preprocess.
class HostWorkerPool {
  public:
    explicit HostWorkerPool(size_t n_threads = 4u) {
        workers_.reserve(n_threads);
        for (size_t i = 0u; i < n_threads; ++i) {
            workers_.emplace_back([this]() { worker_main(); });
        }
    }

    ~HostWorkerPool() { shutdown(); }

    void enqueue(std::function<void()> task) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                return;
            }
            q_.push_back(std::move(task));
        }
        cv_.notify_one();
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) {
                return;
            }
            stop_ = true;
        }
        cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
    }

  private:
    void worker_main() {
        for (;;) {
            std::function<void()> fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_ || !q_.empty(); });
                if (stop_ && q_.empty()) {
                    return;
                }
                fn = std::move(q_.front());
                q_.pop_front();
            }
            try {
                fn();
            } catch (...) {
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> q_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

} // namespace nc::serve
