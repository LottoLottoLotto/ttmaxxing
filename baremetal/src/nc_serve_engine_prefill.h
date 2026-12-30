// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Dedicated single-owner device scheduler (`NcServeEngine`): admission, Vision LRU + ViT encode,
// CoW prefix-cache restore/save + MTP stitch, chunked prefill, and Stage 1/2 idle power control.
#pragma once

#include "nc_serve.h"
#include "nc_serve_slot.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace nc {

class NcServeEngine {
  public:
    NcServeEngine(NcRuntime &rt, const NcTekkenTokenizer &tok, NcGrammarCache &gcache, serve::VisionEmbedCache &vcache,
                  OutboundQueue &outq, ServeHealthSnapshot &health, const NcServeConfig &cfg)
        : rt_(rt),
          pcache_(rt, cfg.kv_pages),
          tok_(tok),
          gcache_(gcache),
          vcache_(vcache),
          outq_(outq),
          health_(health),
          cfg_(cfg),
          max_batch_(std::min<uint32_t>(std::max<uint32_t>(cfg.max_batch, 1u), NC_MAX_BATCH)) {
        for (uint32_t u = 0u; u < NC_MAX_BATCH; ++u) {
            slots_[u].reset(u);
        }
        health_.model = cfg.model_id;
        health_.max_slots.store(max_batch_, std::memory_order_relaxed);
        health_.kv_total_pages.store(pcache_.num_pages(), std::memory_order_relaxed);
        if (const char *fe = std::getenv("TT_NC_TEST_FAULT_AFTER_REQUESTS"); fe && *fe) {
            const long v = std::strtol(fe, nullptr, 10);
            if (v > 0) {
                test_fault_after_reqs_ = uint64_t(v);
            }
        }
        update_health();
    }

    ~NcServeEngine() { stop(); }

    void start() {
        stop_flag_.store(false, std::memory_order_release);
        health_.ready.store(true, std::memory_order_release);
        worker_ = std::thread([this]() { run_loop(); });
    }

    void stop() {
        stop_flag_.store(true, std::memory_order_release);
        cv_.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        health_.ready.store(false, std::memory_order_release);
    }

    void enqueue(std::unique_ptr<PreparedRequest> pr) {
        if (health_.faulted.load(std::memory_order_acquire)) {
            send_error(pr->req, 503,
                       "Server is faulted after an unrecoverable device error: " + health_.get_fault_reason(),
                       "service_unavailable");
            return;
        }
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            pending_.push_back(std::move(pr));
            health_.queued_requests.store(uint32_t(pending_.size()), std::memory_order_relaxed);
        }
        cv_.notify_one();
    }

    void notify() { cv_.notify_one(); }

  private:
    void send_error(const ServeRequest &req, int status, const std::string &msg,
                    const char *err_type = "invalid_request_error") {
        if (req.disconnected()) {
            return;
        }
        OutboundMsg m{};
        m.conn_id = req.conn_id;
        m.kind = OutboundMsg::Kind::HttpResponse;
        m.status = status;
        m.keep_alive = false;
        m.payload = "{\"error\":{\"message\":";
        json_append_escaped(m.payload, msg);
        m.payload.append(",\"type\":\"");
        m.payload.append(err_type ? err_type : "invalid_request_error");
        m.payload.append("\"}}");
        outq_.push(std::move(m));
    }

    void update_health() {
        uint32_t active_s = 0u;
        for (uint32_t u = 0u; u < max_batch_; ++u) {
            if (slots_[u].in_use) {
                ++active_s;
            }
        }
        health_.kv_active_pages.store(pcache_.active_pages_count(), std::memory_order_relaxed);
        health_.kv_free_pages.store(pcache_.free_pages(), std::memory_order_relaxed);
        health_.kv_cached_pages.store(pcache_.cached_only_pages_count(), std::memory_order_relaxed);
        health_.active_slots.store(active_s, std::memory_order_relaxed);
        health_.prefix_snaps.store(pcache_.valid_snapshot_count(), std::memory_order_relaxed);
        health_.idle_stage.store(rt_.session().idle_stage(), std::memory_order_relaxed);
    }

    void release_slot_clean(uint32_t u) {
        pcache_.release_slot(u);
        slots_[u].reset(u);
        update_health();
    }

    void wake_if_idle() {
        if (rt_.session().idle_stage() != 0) {
            rt_.session().set_idle_stage(0);
            health_.idle_stage.store(0, std::memory_order_relaxed);
        }
        last_active_ts_ = std::chrono::steady_clock::now();
    }

    void maybe_enter_idle() {
        const auto now = std::chrono::steady_clock::now();
        const double idle_s = std::chrono::duration<double>(now - last_active_ts_).count();
        const int cur = rt_.session().idle_stage();
        if (cur < 1 && cfg_.idle_stage1_sec > 0u && idle_s >= double(cfg_.idle_stage1_sec)) {
            // Hard Law #7: park on Decode overlay BEFORE idle so wake at 1350 MHz is always safe
            // and subsequent Prefill/Vision switch_overlay() always re-applies 850/1050 MHz cap!
            if (rt_.active_overlay() != NcActiveOverlay::Decode && rt_.active_overlay() != NcActiveOverlay::DecodeB1) {
                rt_.switch_overlay(NcActiveOverlay::Decode);
            }
            rt_.session().set_idle_stage(1);
            update_health();
        } else if (cur < 2 && cfg_.idle_stage2_sec > 0u && idle_s >= double(cfg_.idle_stage2_sec)) {
            // Hard Law #5: Stage 2 (TENSIX_ENABLE=0, MRISC_PHY_WAKEUP=1) ONLY; Stage 3 strictly OFF!
            rt_.session().set_idle_stage(2);
            update_health();
        }
    }

    void save_all_decoding_mtp_h() {
        std::vector<float> tmp;
        for (uint32_t u = 0u; u < max_batch_; ++u) {
            auto &st = slots_[u];
            if (!st.in_use || st.phase != SlotPhase::Decoding || !st.h_on_device) {
                continue;
            }
            st.saved_mtp_h.resize(st.prev_h_rows.size());
            for (size_t j = 0u; j < st.prev_h_rows.size(); ++j) {
                rt_.read_mtp_hidden(st.prev_h_rows[j], tmp);
                auto &dst = st.saved_mtp_h[j];
                dst.resize(kDim);
                for (size_t d = 0u; d < kDim; ++d) {
                    dst[d] = f32_to_bf16_exact(tmp[d]);
                }
            }
            st.h_on_device = false;
        }
    }

    bool build_embed_override(const PreparedRequest &pr, uint32_t start, uint32_t cnt,
                              std::vector<uint16_t> &out) const {
        if (pr.images.empty()) {
            return false;
        }
        bool has_img = false;
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (pr.prompt_tokens[start + i] == uint32_t(kTokImg)) {
                has_img = true;
                break;
            }
        }
        if (!has_img) {
            return false;
        }
        const uint16_t *emb = rt_.tok_emb_ptr();
        out.resize(size_t(cnt) * kDim);
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t p = start + i;
            const uint32_t tid = pr.prompt_tokens[p];
            if (tid != uint32_t(kTokImg)) {
                std::memcpy(out.data() + size_t(i) * kDim, emb + size_t(tid) * kDim, kDim * sizeof(uint16_t));
                continue;
            }
            bool mapped = false;
            for (size_t im = 0u; im < pr.image_tok_offsets.size(); ++im) {
                const uint32_t off = pr.image_tok_offsets[im];
                const uint32_t slen = pr.image_span_lens[im];
                if (p >= off && p < off + slen && pr.vision_embeds[im]) {
                    const uint32_t wt = pr.images[im].w_toks;
                    const uint32_t rel = p - off;
                    const uint32_t row = rel / (wt + 1u);
                    const uint32_t col = rel % (wt + 1u);
                    const uint32_t erow = row * wt + col;
                    if (erow < pr.image_tok_counts[im]) {
                        std::memcpy(out.data() + size_t(i) * kDim,
                                    pr.vision_embeds[im]->data() + size_t(erow) * kDim, kDim * sizeof(uint16_t));
                        mapped = true;
                    }
                    break;
                }
            }
            if (!mapped) {
                std::memcpy(out.data() + size_t(i) * kDim, emb + size_t(tid) * kDim, kDim * sizeof(uint16_t));
            }
        }
        return true;
    }

    void run_mtp_stitch(ActiveSlot &st, uint32_t prefix_len) {
        const auto &pr = *st.prep;
        if (!cfg_.enable_mtp || !rt_.has_mtp() || prefix_len == 0u || prefix_len >= pr.prompt_tokens.size()) {
            return;
        }
        NcMtpStepArgs ma{};
        ma.token_ids = {pr.prompt_tokens[prefix_len]};
        ma.pos_ids = {prefix_len - 1u};
        ma.slot_ids = {st.slot_id};
        ma.h_src_row = {uint8_t(NC_PF_MTP_H_ROW)};
        ma.use_prev_hidden = false;
        ma.commit = true;
        ma.run_lm_head = false;
        ma.lmh_flags = NC_LMH_FLAG_SKIP_SAVE_H;
        std::vector<uint16_t> ov;
        if (build_embed_override(pr, prefix_len, 1u, ov)) {
            ma.embed_override_bf16 = &ov;
        }
        rt_.mtp_step(ma);
    }

    void sweep_disconnected() {
        for (uint32_t u = 0u; u < max_batch_; ++u) {
            if (slots_[u].in_use && slots_[u].prep && slots_[u].prep->req.disconnected()) {
                release_slot_clean(u);
            }
        }
        std::lock_guard<std::mutex> lk(q_mu_);
        while (!pending_.empty() && pending_.front()->req.disconnected()) {
            pending_.pop_front();
        }
        health_.queued_requests.store(uint32_t(pending_.size()), std::memory_order_relaxed);
    }

    void admit_pending() {
        for (uint32_t u = 0u; u < max_batch_; ++u) {
            if (slots_[u].in_use) {
                continue;
            }
            std::unique_ptr<PreparedRequest> cand;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                while (!pending_.empty() && pending_.front()->req.disconnected()) {
                    pending_.pop_front();
                }
                if (pending_.empty()) {
                    health_.queued_requests.store(0u, std::memory_order_relaxed);
                    break;
                }
                const auto &front = *pending_.front();
                const uint32_t plen = uint32_t(front.prompt_tokens.size());
                const uint32_t max_prompt_toks = NcPrefixCache::max_admissible_prompt_tokens(pcache_.num_pages());
                if (plen == 0u || plen > max_prompt_toks) {
                    cand = std::move(pending_.front());
                    pending_.pop_front();
                    health_.queued_requests.store(uint32_t(pending_.size()), std::memory_order_relaxed);
                } else {
                    const NcPrefixCache::MatchResult m =
                        cfg_.enable_prefix_cache
                            ? pcache_.find_longest_match(front.prompt_tokens, front.image_spans)
                            : NcPrefixCache::MatchResult{};
                    const uint32_t need = NcPrefixCache::estimate_new_pages(plen + 1u, m.matched_tokens) + 2u;
                    uint32_t reserved_uninit = 0u;
                    for (uint32_t k = 0u; k < max_batch_; ++k) {
                        if (slots_[k].in_use && slots_[k].pf_cursor == UINT32_MAX && slots_[k].prep) {
                            const uint32_t kl = uint32_t(slots_[k].prep->prompt_tokens.size());
                            reserved_uninit += ((kl + NC_DSA_PAGE_TOKS - 1u) / NC_DSA_PAGE_TOKS) + 2u;
                        }
                    }
                    if (pcache_.available_pages_with_eviction(m.snap_idx) < need + reserved_uninit) {
                        break; // Oversubscription backpressure: wait for active slot to free pages
                    }
                    cand = std::move(pending_.front());
                    pending_.pop_front();
                    health_.queued_requests.store(uint32_t(pending_.size()), std::memory_order_relaxed);
                }
            }
            if (!cand) {
                break;
            }
            const uint32_t plen = uint32_t(cand->prompt_tokens.size());
            const uint32_t max_prompt_toks = NcPrefixCache::max_admissible_prompt_tokens(pcache_.num_pages());
            if (plen == 0u || plen > max_prompt_toks) {
                send_error(cand->req, 400,
                           "Prompt length (" + std::to_string(plen) + " tokens) exceeds KV cache capacity (" +
                               std::to_string(max_prompt_toks) + " tokens max)");
                continue;
            }
            wake_if_idle();
            auto &st = slots_[u];
            st.reset(u);
            st.in_use = true;
            st.rng = NcRng(cand->req.sampling.seed);
            st.stop_buf.init(cand->req.stop_seqs);
            const bool parse_tools = cand->req.has_tools && cand->req.grammar_spec.mode != GrammarMode::ToolChoiceNone;
            if (cand->req.endpoint != EndpointKind::Completions) {
                st.parser = std::make_unique<NcResponseParser>(tok_, cand->req.sampling.seed ^ 0x4D495354ULL,
                                                               parse_tools);
            }
            if (cand->req.grammar_spec.mode != GrammarMode::None) {
                st.grammar = std::make_unique<NcRequestGrammar>(gcache_, cand->req.grammar_spec);
            }
            bool need_vis = false;
            for (size_t im = 0u; im < cand->images.size(); ++im) {
                if (!cand->vision_embeds[im]) {
                    serve::CachedVisionEntry ce{};
                    if (vcache_.lookup(cand->images[im].hash, ce)) {
                        cand->vision_embeds[im] = ce.embeds_bf16;
                    }
                }
                if (!cand->vision_embeds[im]) {
                    need_vis = true;
                }
            }
            st.prep = std::move(cand);
            st.phase = need_vis ? SlotPhase::VisionEncoding : SlotPhase::Prefilling;
            st.pf_cursor = UINT32_MAX; // Sentinel: prefix restore not yet initialized
            health_.total_requests.fetch_add(1u, std::memory_order_relaxed);
            update_health();
            if (test_fault_after_reqs_ > 0u) {
                ++admitted_count_;
                if (admitted_count_ == test_fault_after_reqs_) {
                    throw std::runtime_error("Injected test device fault (TT_NC_TEST_FAULT_AFTER_REQUESTS)");
                }
            }
        }
    }

    bool has_decoding_slots() const {
        for (uint32_t u = 0u; u < max_batch_; ++u) {
            if (slots_[u].in_use && slots_[u].phase == SlotPhase::Decoding) {
                return true;
            }
        }
        return false;
    }

    bool step_vision() {
        for (uint32_t u = 0u; u < max_batch_; ++u) {
            auto &st = slots_[u];
            if (!st.in_use || st.phase != SlotPhase::VisionEncoding) {
                continue;
            }
            auto &pr = *st.prep;
            if (!rt_.has_vision() || !cfg_.enable_vision) {
                send_error(pr.req, 400, "Vision encoder is not loaded");
                release_slot_clean(u);
                return true;
            }
            const uint32_t quota = has_decoding_slots() ? 4u : 16u;
            uint32_t done_now = 0u;
            while (st.next_vis_idx < pr.images.size() && done_now < quota) {
                if (pr.req.disconnected()) {
                    release_slot_clean(u);
                    return true;
                }
                const size_t im = st.next_vis_idx++;
                if (!pr.vision_embeds[im]) {
                    serve::CachedVisionEntry ce{};
                    if (vcache_.lookup(pr.images[im].hash, ce)) {
                        pr.vision_embeds[im] = ce.embeds_bf16;
                    }
                }
                if (!pr.vision_embeds[im]) {
                    auto emb = std::make_shared<std::vector<uint16_t>>();
                    rt_.encode_vision(pr.images[im].patches_bf16, pr.images[im].h_p, pr.images[im].w_p, *emb);
                    serve::CachedVisionEntry ce{};
                    ce.h_p = pr.images[im].h_p;
                    ce.w_p = pr.images[im].w_p;
                    ce.h_toks = pr.images[im].h_toks;
                    ce.w_toks = pr.images[im].w_toks;
                    ce.embeds_bf16 = emb;
                    vcache_.insert(pr.images[im].hash, ce);
                    pr.vision_embeds[im] = std::move(emb);
                    ++done_now;
                }
            }
            if (st.next_vis_idx >= pr.images.size()) {
                st.phase = SlotPhase::Prefilling;
                st.pf_cursor = UINT32_MAX;
            }
            return true;
        }
        return false;
    }

    void init_slot_prefill(ActiveSlot &st) {
        auto &pr = *st.prep;
        const uint32_t u = st.slot_id;
        const uint32_t plen = uint32_t(pr.prompt_tokens.size());
        const NcPrefixCache::MatchResult m =
            cfg_.enable_prefix_cache ? pcache_.find_longest_match(pr.prompt_tokens, pr.image_spans)
                                     : NcPrefixCache::MatchResult{};
        st.matched_snap_idx = m.snap_idx;
        st.cached_tokens = m.matched_tokens;
        if (m.snap_idx >= 0) {
            st.pf_cursor = pcache_.restore_snapshot_to_slot(u, m.snap_idx);
        } else {
            pcache_.release_slot(u);
            rt_.zero_slot_fast(u, u, NC_PF_MTP_H_ROW);
            st.pf_cursor = 0u;
        }
        pcache_.ensure_slot_capacity(u, plen, m.snap_idx);
        if (st.pf_cursor > 0u) {
            run_mtp_stitch(st, st.pf_cursor);
        }
        st.next_ckpt_idx = 0u;
        while (st.next_ckpt_idx < pr.checkpoints.size() && pr.checkpoints[st.next_ckpt_idx] <= st.pf_cursor) {
            ++st.next_ckpt_idx;
        }
        update_health();
    }

    bool has_decoding_h_at_pf_row() const {
        for (uint32_t u = 0u; u < max_batch_; ++u) {
            const auto &st = slots_[u];
            if (!st.in_use || st.phase != SlotPhase::Decoding || !st.h_on_device) {
                continue;
            }
            for (uint8_t r : st.prev_h_rows) {
                if (r == uint8_t(NC_PF_MTP_H_ROW)) {
                    return true;
                }
            }
        }
        return false;
    }

    bool step_prefill();
    void finish_slot_prefill(ActiveSlot &st);
    void step_decode_exact(const std::vector<uint32_t> &exact_u);
    void step_decode_spec(std::vector<uint32_t> &spec_u);
    void run_loop();

    NcRuntime &rt_;
    NcPrefixCache pcache_;
    const NcTekkenTokenizer &tok_;
    NcGrammarCache &gcache_;
    serve::VisionEmbedCache &vcache_;
    OutboundQueue &outq_;
    ServeHealthSnapshot &health_;
    NcServeConfig cfg_;
    uint32_t max_batch_ = 8u;

    std::array<ActiveSlot, NC_MAX_BATCH> slots_{};
    std::mutex q_mu_;
    std::condition_variable cv_;
    std::deque<std::unique_ptr<PreparedRequest>> pending_;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_;
    std::chrono::steady_clock::time_point last_active_ts_ = std::chrono::steady_clock::now();
    uint64_t test_fault_after_reqs_ = 0u;
    uint64_t admitted_count_ = 0u;
};

} // namespace nc
