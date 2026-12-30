// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Core serving types, stop-sequence streaming hold buffer, thread-safe outbound queue,
// and atomic health snapshot for `tt-lab nc-serve`.
#pragma once

#include "nc_grammar_driver.h"
#include "nc_media_cache.h"
#include "nc_prefix_cache.h"
#include "nc_sampler.h"
#include "nc_tekken.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/random.h>
#include <unistd.h>
#include <vector>

namespace nc {

enum class EndpointKind : uint8_t {
    ChatCompletions = 0u,
    Completions = 1u,
    Responses = 2u,
};

struct LogprobCand {
    std::string raw_bytes;
    float logprob = 0.0f;
};

struct TokenLogprob {
    std::string raw_bytes;
    float logprob = 0.0f;
    std::vector<LogprobCand> top;
};

inline uint64_t draw_csprng_seed() {
    uint64_t v = 0u;
    const ssize_t r = ::getrandom(&v, sizeof(v), 0);
    if (r == ssize_t(sizeof(v)) && v != 0u) {
        return v;
    }
    const auto now = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    static std::atomic<uint64_t> ctr{1u};
    return NcRng::splitmix64(now ^ (ctr.fetch_add(1u, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ULL));
}

inline uint64_t hash_seed_str(std::string_view raw) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : raw) {
        h ^= uint64_t(c);
        h *= 1099511628211ULL;
    }
    return NcRng::splitmix64(h);
}

inline std::string make_req_id(EndpointKind ep, uint64_t seq) {
    const char *pfx = (ep == EndpointKind::Responses)     ? "resp_"
                      : (ep == EndpointKind::Completions) ? "cmpl-"
                                                          : "chatcmpl-";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%012llx", pfx, (unsigned long long)(seq ^ 0x5A3C96E12B4DULL));
    return std::string(buf);
}

struct ServeRequest {
    EndpointKind endpoint = EndpointKind::ChatCompletions;
    std::string model;
    std::string req_id;
    int64_t created_unix = 0;
    uint64_t conn_id = 0u;
    bool keep_alive = true;
    std::shared_ptr<std::atomic<bool>> disconnect_flag;
    std::chrono::steady_clock::time_point t_arrive = std::chrono::steady_clock::now();

    bool stream = false;
    bool include_usage = false;
    uint32_t max_tokens = 32768u;

    NcSamplingParams sampling{};
    bool has_seed = false;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    bool ignore_eos = false;

    bool want_logprobs = false;
    uint32_t top_logprobs = 0u; // 0..20 for chat, 1..5 for completions

    std::vector<std::string> stop_seqs;
    bool parallel_tool_calls = true;
    bool has_tools = false;

    // Chat / Responses fields
    std::vector<ChatMessage> messages;
    std::vector<ToolSpec> tools;
    ChatTemplateOptions template_opts{};
    CompiledGrammarSpec grammar_spec{};

    // Raw `/v1/completions` fields
    std::string raw_prompt;
    bool echo = false;

    bool disconnected() const {
        return disconnect_flag && disconnect_flag->load(std::memory_order_acquire);
    }
};

struct PreparedRequest {
    ServeRequest req;
    std::vector<uint32_t> prompt_tokens;
    uint32_t sys_end = 0u;
    std::vector<uint32_t> checkpoints; // Strictly ascending strategic prefix checkpoints
    std::vector<ImageSpanTag> image_spans;
    std::vector<serve::PreparedImage> images;
    std::vector<std::shared_ptr<const std::vector<uint16_t>>> vision_embeds; // null if not yet cached
    std::vector<uint32_t> image_tok_offsets;
    std::vector<uint32_t> image_tok_counts;
    std::vector<uint32_t> image_span_lens;
};

// Streaming stop-sequence hold-back buffer: guarantees partial stop prefixes NEVER leak over SSE!
class StopHoldBuffer {
  public:
    void init(const std::vector<std::string> &stops) {
        stops_.clear();
        max_len_ = 0u;
        for (const auto &s : stops) {
            if (!s.empty()) {
                stops_.push_back(s);
                max_len_ = std::max(max_len_, s.size());
            }
        }
        hold_.clear();
        hit_ = false;
    }

    bool active() const { return !stops_.empty(); }
    bool hit() const { return hit_; }

    // Push newly decoded content; appends safe bytes to `emit_out`. Returns true iff a stop matched.
    bool push(std::string_view piece, std::string &emit_out) {
        if (hit_) {
            return true;
        }
        if (stops_.empty()) {
            emit_out.append(piece.data(), piece.size());
            return false;
        }
        hold_.append(piece.data(), piece.size());
        size_t best_pos = std::string::npos;
        for (const auto &s : stops_) {
            const size_t p = hold_.find(s);
            if (p != std::string::npos && p < best_pos) {
                best_pos = p;
            }
        }
        if (best_pos != std::string::npos) {
            if (best_pos > 0u) {
                emit_out.append(hold_.data(), best_pos);
            }
            hold_.clear();
            hit_ = true;
            return true;
        }
        // Hold back the longest trailing suffix of `hold_` that is a prefix of any stop string.
        size_t keep = 0u;
        const size_t max_k = std::min(hold_.size(), (max_len_ > 0u) ? (max_len_ - 1u) : 0u);
        for (size_t k = max_k; k > 0u; --k) {
            const std::string_view suf(hold_.data() + hold_.size() - k, k);
            bool is_pfx = false;
            for (const auto &s : stops_) {
                if (s.size() > k && std::string_view(s.data(), k) == suf) {
                    is_pfx = true;
                    break;
                }
            }
            if (is_pfx) {
                keep = k;
                break;
            }
        }
        const size_t safe = hold_.size() - keep;
        if (safe > 0u) {
            emit_out.append(hold_.data(), safe);
            hold_.erase(0u, safe);
        }
        return false;
    }

    void flush(std::string &emit_out) {
        if (!hold_.empty()) {
            emit_out.append(hold_);
            hold_.clear();
        }
    }

  private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0u;
    std::string hold_;
    bool hit_ = false;
};

struct OutboundMsg {
    enum class Kind : uint8_t { HttpResponse, SseStart, SseChunk, SseEnd };
    uint64_t conn_id = 0u;
    Kind kind = Kind::HttpResponse;
    int status = 200;
    bool keep_alive = true;
    std::string payload;
};

class OutboundQueue {
  public:
    explicit OutboundQueue(int wakeup_write_fd = -1) : wake_fd_(wakeup_write_fd) {}

    void set_wakeup_fd(int fd) { wake_fd_ = fd; }

    void begin_batch() {
        batching_ = true;
        batch_dirty_ = false;
    }

    void end_batch() {
        batching_ = false;
        if (batch_dirty_) {
            batch_dirty_ = false;
            notify_wakeup();
        }
    }

    void push(OutboundMsg msg) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            q_.push_back(std::move(msg));
        }
        if (batching_) {
            batch_dirty_ = true;
            return;
        }
        notify_wakeup();
    }

    void drain(std::vector<OutboundMsg> &out) {
        std::lock_guard<std::mutex> lk(mu_);
        out.swap(q_);
        q_.clear();
    }

  private:
    void notify_wakeup() {
        if (wake_fd_ >= 0) {
            const char b = 1;
            const ssize_t ignored = ::write(wake_fd_, &b, 1u);
            (void)ignored;
        }
    }

    int wake_fd_ = -1;
    bool batching_ = false;
    bool batch_dirty_ = false;
    std::mutex mu_;
    std::vector<OutboundMsg> q_;
};

struct ServeHealthSnapshot {
    std::string model{};
    std::atomic<bool> ready{false};
    std::atomic<bool> faulted{false};
    mutable std::mutex fault_mu;
    std::string fault_reason{};
    std::atomic<uint32_t> kv_active_pages{0u};
    std::atomic<uint32_t> kv_free_pages{0u};
    std::atomic<uint32_t> kv_cached_pages{0u};
    std::atomic<uint32_t> kv_total_pages{0u};
    std::atomic<uint32_t> active_slots{0u};
    std::atomic<uint32_t> max_slots{NC_MAX_BATCH};
    std::atomic<uint32_t> queued_requests{0u};
    std::atomic<uint32_t> prefix_snaps{0u};
    std::atomic<int> idle_stage{0};
    std::atomic<uint64_t> total_requests{0u};
    std::atomic<uint64_t> total_gen_tokens{0u};

    void latch_fault(const std::string &reason) {
        {
            std::lock_guard<std::mutex> lk(fault_mu);
            if (fault_reason.empty()) {
                fault_reason = reason.empty() ? std::string("Unrecoverable device fault") : reason;
            }
        }
        ready.store(false, std::memory_order_release);
        faulted.store(true, std::memory_order_release);
    }

    std::string get_fault_reason() const {
        std::lock_guard<std::mutex> lk(fault_mu);
        return fault_reason;
    }
};

} // namespace nc
