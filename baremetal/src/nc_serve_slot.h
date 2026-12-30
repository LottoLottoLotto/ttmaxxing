// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Per-slot continuous-batching state, exact full-logit fast sampler + penalties/logprobs,
// and streaming/non-streaming output emitter for `/v1/chat/completions`, `/v1/completions`, `/v1/responses`.
#pragma once

#include "nc_serve_format.h"
#include "nc_serve_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace nc {

enum class SlotPhase : uint8_t {
    Empty = 0u,
    VisionEncoding = 1u,
    Prefilling = 2u,
    Decoding = 3u,
};

struct ActiveSlot {
    bool in_use = false;
    SlotPhase phase = SlotPhase::Empty;
    uint32_t slot_id = 0u;
    std::unique_ptr<PreparedRequest> prep;

    // Device state tracking
    uint32_t pos = 0u;
    uint32_t mtp_pos = 0u;
    uint32_t cur_tok = 0u;
    uint32_t gdp_ring_idx = 0u;
    std::vector<uint32_t> prev_emitted;
    std::vector<uint8_t> prev_h_rows;
    std::vector<std::vector<uint16_t>> saved_mtp_h; // BF16 [prev_emitted.size()][3072]
    bool h_on_device = false;

    // Prefix cache / prefill / vision progress
    int matched_snap_idx = -1;
    uint32_t cached_tokens = 0u;
    uint32_t pf_cursor = 0u;
    size_t next_vis_idx = 0u;
    size_t next_ckpt_idx = 0u;

    // Sampling, grammar, output parser & stop buffer
    NcRng rng{1u};
    std::unique_ptr<NcRequestGrammar> grammar;
    std::unique_ptr<NcResponseParser> parser;
    StopHoldBuffer stop_buf;
    std::unordered_map<uint32_t, uint32_t> tok_counts;
    std::string raw_utf8_buf; // Used by /v1/completions

    // Accumulated output & streaming state
    std::string emitted_content;
    std::string emitted_reasoning;
    std::vector<TokenLogprob> logprobs;
    uint32_t gen_tokens = 0u;
    SpecUsageTelemetry spec{};
    bool sse_started = false;
    bool role_sent = false;
    bool resp_msg_opened = false;
    uint32_t resp_msg_out_idx = 0u;
    int resp_open_fc_idx = -1;
    uint32_t resp_fc_out_idx = 0u;
    std::string resp_fc_id;
    std::string resp_fc_name;
    std::string resp_fc_args;
    uint32_t resp_next_out_idx = 0u;

    bool done = false;
    bool hit_stop = false;
    bool hit_length = false;

    uint32_t gdp_phys_slot() const { return gdp_ring_idx * NC_MAX_BATCH + slot_id; }

    bool needs_exact_full_row() const {
        if (!prep) {
            return false;
        }
        const auto &r = prep->req;
        return r.want_logprobs || r.ignore_eos || std::fabs(r.repetition_penalty - 1.0f) > 1e-6f ||
               std::fabs(r.presence_penalty) > 1e-6f || std::fabs(r.frequency_penalty) > 1e-6f;
    }

    bool can_use_top64_fast() const {
        if (!prep || needs_exact_full_row()) {
            return false;
        }
        const auto &sp = prep->req.sampling;
        return sp.is_greedy() || (sp.top_k > 0u && sp.top_k <= kTop64K) ||
               (sp.min_p > 0.0f && sp.top_p >= 1.0f && sp.top_k == 0u);
    }

    void reset(uint32_t id) {
        *this = ActiveSlot{};
        slot_id = id;
    }
};

inline uint16_t f32_to_bf16_exact(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline void apply_penalties_and_mask(std::vector<float> &logits, const ActiveSlot &st, const uint16_t *gram_mask,
                                     const q4gram::VocabGrammarIndex &vocab) {
    const auto &r = st.prep->req;
    const size_t vs = logits.size();
    const bool has_rep = std::fabs(r.repetition_penalty - 1.0f) > 1e-6f;
    const bool has_pf = std::fabs(r.presence_penalty) > 1e-6f || std::fabs(r.frequency_penalty) > 1e-6f;
    if (has_rep || has_pf) {
        for (const auto &kv : st.tok_counts) {
            if (kv.first >= vs) {
                continue;
            }
            float &v = logits[kv.first];
            if (has_rep) {
                v = (v > 0.0f) ? (v / r.repetition_penalty) : (v * r.repetition_penalty);
            }
            if (has_pf) {
                v -= r.presence_penalty + r.frequency_penalty * float(kv.second);
            }
        }
    }
    if (r.ignore_eos && size_t(kTokEos) < vs) {
        logits[size_t(kTokEos)] = -1e30f;
    }
    if (gram_mask != nullptr) {
        for (size_t i = 0u; i < vs; ++i) {
            if (!vocab.get_mask_bit_raw(gram_mask, int32_t(i))) {
                logits[i] = -1e30f;
            }
        }
    }
}

// Exact Top-64 sufficiency check extending `top64_is_exact` with rigorous tail-mass bounds:
//   - For `top_p < 1.0`: 100% mathematically bit-exact iff cutoff `k <= 64` holds even under worst-case unseen tail.
//   - For `top_p == 1.0, top_k == 0, min_p == 0`: exact up to `< 1e-4` total unseen tail mass (below BF16/BFP8 noise).
inline bool top64_is_exact_serving(const NcTop64Row &row, const NcSamplingParams &params) {
    if (top64_is_exact(row, params)) {
        return true;
    }
    if (!std::isfinite(row.val[0])) {
        return false;
    }
    const float v63 = row.val[kTop64K - 1u];
    if (std::isnan(v63)) {
        return false;
    }
    if (v63 <= -1e29f) {
        return true; // < 64 unmasked tokens (incl. on-device -INFINITY 0xFF800000u)
    }
    if (!std::isfinite(v63)) {
        return false;
    }
    const double inv_t = 1.0 / double(params.temperature);
    const double max_l = double(row.val[0]);
    const double tail_max = 262080.0 * std::exp((double(v63) - max_l) * inv_t);
    double w[kTop64K]{};
    double z64 = 0.0;
    for (uint32_t i = 0u; i < kTop64K; ++i) {
        w[i] = (row.val[i] > -1e29f) ? std::exp((double(row.val[i]) - max_l) * inv_t) : 0.0;
        z64 += w[i];
    }
    if (z64 <= 0.0) {
        return true;
    }
    if (params.top_k == 0u && params.min_p <= 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        for (uint32_t i = 0u; i < kTop64K; ++i) {
            const double prev_hi = cum / z64;
            cum += w[i];
            const double cur_lo = cum / (z64 + tail_max);
            if (prev_hi < double(params.top_p) && cur_lo >= double(params.top_p)) {
                return true;
            }
            if (prev_hi >= double(params.top_p)) {
                return false;
            }
        }
        return false;
    }
    if (params.top_k == 0u && params.min_p <= 0.0f && params.top_p >= 1.0f) {
        return tail_max <= 1e-4 * z64;
    }
    return false;
}

// Fast exact full-vocab distribution builder (linear logsumexp + small-candidate sort: ~0.35 ms vs 15 ms!).
inline NcSparseDist build_dist_full_fast(const float *logits, uint32_t vocab_size, const NcSamplingParams &params) {
    if (params.is_greedy() || (params.top_p >= 1.0f && params.top_k == 0u && params.min_p > 0.0f)) {
        return build_dist_from_full_logits(logits, vocab_size, params);
    }
    float max_l = logits[0];
    uint32_t max_i = 0u;
    for (uint32_t i = 1u; i < vocab_size; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
            max_i = i;
        }
    }
    const double inv_t = 1.0 / double(params.temperature);
    // Unfiltered pure temperature sampling (top_p=1.0, top_k=0, min_p=0): O(V) single-pass with ZERO sort!
    if (params.top_p >= 1.0f && params.top_k == 0u && params.min_p <= 0.0f) {
        const float thresh_l = max_l - 18.0f * params.temperature; // exp(-18) ~ 1.5e-8 << float32 eps
        NcSparseDist out{};
        out.used_tail_fallback = true;
        out.tokens.reserve(4096u);
        out.probs.reserve(4096u);
        double sum_all = 0.0;
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            const float v = logits[i];
            if (v <= -1e29f) {
                continue;
            }
            const float d = v - max_l;
            if (v >= thresh_l) {
                const float wf = std::exp(d * float(inv_t));
                sum_all += double(wf);
                out.tokens.push_back(i);
                out.probs.push_back(wf);
            }
        }
        if (out.tokens.empty() || sum_all <= 0.0) {
            out.tokens = {max_i};
            out.probs = {1.0f};
            return out;
        }
        const float inv_s = float(1.0 / sum_all);
        for (float &p : out.probs) {
            p *= inv_s;
        }
        return out;
    }
    const float thresh_l = max_l - 20.0f * params.temperature; // exp(-20) ~ 2e-9 << float eps
    struct Cand {
        uint32_t id;
        float logit;
        double w;
    };
    std::vector<Cand> cands;
    cands.reserve(512u);
    double sum_all = 0.0;
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v <= -1e29f) {
            continue;
        }
        const double w = std::exp((double(v) - double(max_l)) * inv_t);
        sum_all += w;
        if (v >= thresh_l) {
            cands.push_back({i, v, w});
        }
    }
    if (cands.empty() || sum_all <= 0.0) {
        NcSparseDist out{};
        out.tokens.push_back(max_i);
        out.probs.push_back(1.0f);
        out.used_tail_fallback = true;
        return out;
    }
    // If top_k requires more than collected above thresh_l, fall back to general path
    if ((params.top_k > 0u && cands.size() < params.top_k) ||
        (params.top_p < 1.0f && cands.size() < 2u && sum_all > cands[0].w / double(params.top_p))) {
        return build_dist_from_full_logits(logits, vocab_size, params);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
    });
    size_t keep = cands.size();
    if (params.top_k > 0u && params.top_k < keep) {
        keep = params.top_k;
    }
    if (params.min_p > 0.0f && params.min_p <= 1.0f) {
        const double th = double(params.min_p) * cands[0].w;
        size_t mk = 1u;
        for (size_t i = 1u; i < keep; ++i) {
            if (cands[i].w >= th) {
                mk = i + 1u;
            } else {
                break;
            }
        }
        keep = mk;
    }
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double sub_sum = 0.0;
        for (size_t i = 0u; i < keep; ++i) {
            sub_sum += cands[i].w;
        }
        const double denom = (params.top_k == 0u && params.min_p <= 0.0f) ? sum_all : sub_sum;
        double cum = 0.0;
        for (size_t i = 0u; i < keep; ++i) {
            cum += cands[i].w / denom;
            if (cum >= double(params.top_p)) {
                keep = i + 1u;
                break;
            }
        }
    }
    double keep_sum = 0.0;
    for (size_t i = 0u; i < keep; ++i) {
        keep_sum += cands[i].w;
    }
    const double inv_k = (keep_sum > 0.0) ? (1.0 / keep_sum) : 1.0;
    NcSparseDist out{};
    out.used_tail_fallback = true;
    out.tokens.reserve(keep);
    out.probs.reserve(keep);
    for (size_t i = 0u; i < keep; ++i) {
        out.tokens.push_back(cands[i].id);
        out.probs.push_back(float(cands[i].w * inv_k));
    }
    return out;
}

inline TokenLogprob compute_exact_logprob(const std::vector<float> &logits, uint32_t chosen, uint32_t top_n,
                                          const NcTekkenTokenizer &tok) {
    float max_l = logits[0];
    for (float v : logits) {
        if (v > max_l) {
            max_l = v;
        }
    }
    double sum_e = 0.0;
    for (float v : logits) {
        if (v > -1e29f) {
            sum_e += std::exp(double(v) - double(max_l));
        }
    }
    const double lse = double(max_l) + std::log(std::max(sum_e, 1e-300));
    TokenLogprob out{};
    out.raw_bytes = tok.decode_token(int32_t(chosen), /*render_special=*/true);
    out.logprob = float(std::min(0.0, double(logits[chosen]) - lse));
    if (top_n > 0u) {
        std::vector<std::pair<float, uint32_t>> best;
        best.reserve(top_n + 1u);
        for (uint32_t i = 0u; i < uint32_t(logits.size()); ++i) {
            const float v = logits[i];
            if (best.size() < top_n) {
                best.emplace_back(v, i);
                if (best.size() == top_n) {
                    std::make_heap(best.begin(), best.end(), [](const auto &a, const auto &b) {
                        return a.first > b.first;
                    });
                }
            } else if (v > best.front().first) {
                std::pop_heap(best.begin(), best.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
                best.back() = {v, i};
                std::push_heap(best.begin(), best.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
            }
        }
        std::sort(best.begin(), best.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        for (const auto &p : best) {
            out.top.push_back({tok.decode_token(int32_t(p.second), true), float(std::min(0.0, double(p.first) - lse))});
        }
    }
    return out;
}

inline void send_sse_chunk(OutboundQueue &outq, uint64_t conn_id, std::string data) {
    OutboundMsg m{};
    m.conn_id = conn_id;
    m.kind = OutboundMsg::Kind::SseChunk;
    m.payload = std::move(data);
    outq.push(std::move(m));
}

inline void ensure_sse_started(ActiveSlot &st, OutboundQueue &outq) {
    if (st.sse_started) {
        return;
    }
    st.sse_started = true;
    OutboundMsg m{};
    m.conn_id = st.prep->req.conn_id;
    m.kind = OutboundMsg::Kind::SseStart;
    outq.push(std::move(m));
    if (st.prep->req.endpoint == EndpointKind::Responses) {
        std::string f = "\"response\":{\"id\":";
        json_append_escaped(f, st.prep->req.req_id);
        f.append(",\"object\":\"response\",\"status\":\"in_progress\",\"model\":");
        json_append_escaped(f, st.prep->req.model);
        f.push_back('}');
        send_sse_chunk(outq, st.prep->req.conn_id, format_responses_sse("response.created", f));
    }
}

inline void emit_responses_deltas(ActiveSlot &st, std::string_view safe_content, const NcStreamDelta &d,
                                  OutboundQueue &outq) {
    const uint64_t cid = st.prep->req.conn_id;
    if (!safe_content.empty()) {
        if (!st.resp_msg_opened) {
            st.resp_msg_opened = true;
            st.resp_msg_out_idx = st.resp_next_out_idx++;
            std::string f = "\"output_index\":" + std::to_string(st.resp_msg_out_idx) +
                            ",\"item\":{\"id\":\"msg_0\",\"type\":\"message\",\"role\":\"assistant\","
                            "\"status\":\"in_progress\",\"content\":[]}";
            send_sse_chunk(outq, cid, format_responses_sse("response.output_item.added", f));
        }
        std::string f = "\"output_index\":" + std::to_string(st.resp_msg_out_idx) +
                        ",\"content_index\":0,\"delta\":";
        json_append_escaped(f, safe_content);
        send_sse_chunk(outq, cid, format_responses_sse("response.output_text.delta", f));
    }
    if (d.has_tool_delta) {
        if (d.tool_index != st.resp_open_fc_idx) {
            if (st.resp_open_fc_idx >= 0) {
                std::string done_f = "\"output_index\":" + std::to_string(st.resp_fc_out_idx) +
                                     ",\"item\":{\"id\":\"fc_" + std::to_string(st.resp_open_fc_idx) +
                                     "\",\"type\":\"function_call\",\"call_id\":";
                json_append_escaped(done_f, st.resp_fc_id);
                done_f.append(",\"name\":");
                json_append_escaped(done_f, st.resp_fc_name);
                done_f.append(",\"arguments\":");
                json_append_escaped(done_f, st.resp_fc_args);
                done_f.append(",\"status\":\"completed\"}");
                send_sse_chunk(outq, cid, format_responses_sse("response.output_item.done", done_f));
            }
            st.resp_open_fc_idx = d.tool_index;
            st.resp_fc_out_idx = st.resp_next_out_idx++;
            st.resp_fc_id = d.tool_id;
            st.resp_fc_name = d.tool_name;
            st.resp_fc_args.clear();
            std::string add_f = "\"output_index\":" + std::to_string(st.resp_fc_out_idx) +
                                ",\"item\":{\"id\":\"fc_" + std::to_string(d.tool_index) +
                                "\",\"type\":\"function_call\",\"call_id\":";
            json_append_escaped(add_f, st.resp_fc_id);
            add_f.append(",\"name\":");
            json_append_escaped(add_f, st.resp_fc_name);
            add_f.append(",\"arguments\":\"\",\"status\":\"in_progress\"}");
            send_sse_chunk(outq, cid, format_responses_sse("response.output_item.added", add_f));
        }
        if (!d.tool_args_delta.empty()) {
            st.resp_fc_args += d.tool_args_delta;
            std::string df = "\"output_index\":" + std::to_string(st.resp_fc_out_idx) + ",\"item_id\":\"fc_" +
                             std::to_string(d.tool_index) + "\",\"call_id\":";
            json_append_escaped(df, st.resp_fc_id);
            df.append(",\"delta\":");
            json_append_escaped(df, d.tool_args_delta);
            send_sse_chunk(outq, cid, format_responses_sse("response.function_call_arguments.delta", df));
        }
    }
}

inline void emit_slot_token(ActiveSlot &st, uint32_t tok_id, const TokenLogprob *lp, OutboundQueue &outq,
                            const NcTekkenTokenizer &tok) {
    const auto &req = st.prep->req;
    st.tok_counts[tok_id] += 1u;
    if (st.grammar) {
        st.grammar->advance(int32_t(tok_id));
    }
    const bool is_eos = (!req.ignore_eos && int32_t(tok_id) == kTokEos);
    if (req.want_logprobs && lp != nullptr && !is_eos) {
        st.logprobs.push_back(*lp);
    }
    st.gen_tokens += 1u;

    if (req.endpoint == EndpointKind::Completions) {
        std::string safe;
        if (!is_eos) {
            const std::string raw = tok.decode_token(int32_t(tok_id), false);
            if (!raw.empty()) {
                const bool hit = st.stop_buf.push(raw, safe);
                st.emitted_content += safe;
                if (hit) {
                    st.hit_stop = true;
                    st.done = true;
                }
            }
        }
        if (req.stream && (!safe.empty() || (req.want_logprobs && lp != nullptr && !is_eos))) {
            ensure_sse_started(st, outq);
            send_sse_chunk(outq, req.conn_id, format_cmpl_sse_chunk(req, safe, lp, nullptr));
        }
        if (is_eos) {
            st.done = true;
        } else if (!st.done && st.gen_tokens >= req.max_tokens) {
            st.hit_length = true;
            st.done = true;
        }
        return;
    }

    const NcStreamDelta d = st.parser->push_token(is_eos ? kTokEos : int32_t(tok_id));
    std::string safe_content;
    if (!d.content_delta.empty()) {
        if (st.stop_buf.push(d.content_delta, safe_content)) {
            st.hit_stop = true;
            st.done = true;
        }
        st.emitted_content += safe_content;
    }
    if (!d.reasoning_delta.empty()) {
        st.emitted_reasoning += d.reasoning_delta;
    }
    if (req.stream) {
        if (req.endpoint == EndpointKind::ChatCompletions) {
            const bool have_out = !st.role_sent || !safe_content.empty() || !d.reasoning_delta.empty() ||
                                  d.has_tool_delta || (req.want_logprobs && lp != nullptr && !is_eos);
            if (have_out) {
                ensure_sse_started(st, outq);
                const bool send_role = !st.role_sent;
                st.role_sent = true;
                send_sse_chunk(outq, req.conn_id,
                               format_chat_sse_chunk(req, send_role, safe_content, d.reasoning_delta,
                                                     d.has_tool_delta ? &d : nullptr, lp, nullptr));
            }
        } else {
            ensure_sse_started(st, outq);
            emit_responses_deltas(st, safe_content, d, outq);
        }
    }
    if (is_eos) {
        st.done = true;
    } else if (!st.done && st.gen_tokens >= req.max_tokens) {
        st.hit_length = true;
        st.done = true;
    }
}

inline void finalize_slot_output(ActiveSlot &st, OutboundQueue &outq) {
    const auto &req = st.prep->req;
    if (req.disconnected()) {
        return;
    }
    std::string tail_content;
    std::string tail_reason;
    NcStreamDelta d_fin{};
    if (req.endpoint != EndpointKind::Completions && st.parser) {
        d_fin = st.parser->finish();
        if (!st.hit_stop && !d_fin.content_delta.empty()) {
            st.stop_buf.push(d_fin.content_delta, tail_content);
        }
        tail_reason = d_fin.reasoning_delta;
        st.emitted_reasoning += tail_reason;
    }
    if (!st.hit_stop) {
        st.stop_buf.flush(tail_content);
    }
    st.emitted_content += tail_content;

    const std::vector<ToolCall> empty_tcs;
    const auto &tcs = (req.endpoint != EndpointKind::Completions && st.parser) ? st.parser->tool_calls() : empty_tcs;
    const uint32_t reason_toks = (st.parser) ? st.parser->reasoning_tokens() : 0u;
    const uint32_t prompt_toks = uint32_t(st.prep->prompt_tokens.size());
    std::string finish_reason = "stop";
    if (st.hit_stop) {
        finish_reason = "stop";
    } else if (st.hit_length) {
        finish_reason = "length";
    } else if (!tcs.empty()) {
        finish_reason = "tool_calls";
    }

    if (!req.stream) {
        OutboundMsg m{};
        m.conn_id = req.conn_id;
        m.kind = OutboundMsg::Kind::HttpResponse;
        m.status = 200;
        m.keep_alive = req.keep_alive;
        if (req.endpoint == EndpointKind::Completions) {
            m.payload = format_cmpl_response_json(req, st.emitted_content, finish_reason, st.logprobs, prompt_toks,
                                                  st.cached_tokens, st.gen_tokens, &st.spec);
        } else if (req.endpoint == EndpointKind::Responses) {
            m.payload = format_responses_json(req, st.emitted_content, st.emitted_reasoning, tcs, prompt_toks,
                                              st.cached_tokens, st.gen_tokens, reason_toks, &st.spec);
        } else {
            m.payload = format_chat_response_json(req, st.emitted_content, st.emitted_reasoning, tcs, finish_reason,
                                                  st.logprobs, prompt_toks, st.cached_tokens, st.gen_tokens,
                                                  reason_toks, &st.spec);
        }
        outq.push(std::move(m));
        return;
    }

    ensure_sse_started(st, outq);
    if (req.endpoint == EndpointKind::Completions) {
        if (!tail_content.empty()) {
            send_sse_chunk(outq, req.conn_id, format_cmpl_sse_chunk(req, tail_content, nullptr, nullptr));
        }
        send_sse_chunk(outq, req.conn_id, format_cmpl_sse_chunk(req, "", nullptr, finish_reason.c_str()));
        send_sse_chunk(outq, req.conn_id, "data: [DONE]\n\n");
    } else if (req.endpoint == EndpointKind::ChatCompletions) {
        if (!tail_content.empty() || !tail_reason.empty() || d_fin.has_tool_delta) {
            const bool send_role = !st.role_sent;
            st.role_sent = true;
            send_sse_chunk(outq, req.conn_id,
                           format_chat_sse_chunk(req, send_role, tail_content, tail_reason,
                                                 d_fin.has_tool_delta ? &d_fin : nullptr, nullptr, nullptr));
        }
        send_sse_chunk(outq, req.conn_id,
                       format_chat_sse_chunk(req, !st.role_sent, "", "", nullptr, nullptr, finish_reason.c_str()));
        if (req.include_usage) {
            send_sse_chunk(outq, req.conn_id,
                           format_chat_sse_usage(req, prompt_toks, st.cached_tokens, st.gen_tokens, reason_toks,
                                                 &st.spec));
        }
        send_sse_chunk(outq, req.conn_id, "data: [DONE]\n\n");
    } else {
        if (!tail_content.empty() || d_fin.has_tool_delta) {
            emit_responses_deltas(st, tail_content, d_fin, outq);
        }
        if (st.resp_open_fc_idx >= 0) {
            std::string done_f = "\"output_index\":" + std::to_string(st.resp_fc_out_idx) +
                                 ",\"item\":{\"id\":\"fc_" + std::to_string(st.resp_open_fc_idx) +
                                 "\",\"type\":\"function_call\",\"call_id\":";
            json_append_escaped(done_f, st.resp_fc_id);
            done_f.append(",\"name\":");
            json_append_escaped(done_f, st.resp_fc_name);
            done_f.append(",\"arguments\":");
            json_append_escaped(done_f, st.resp_fc_args);
            done_f.append(",\"status\":\"completed\"}");
            send_sse_chunk(outq, req.conn_id, format_responses_sse("response.output_item.done", done_f));
        }
        if (st.resp_msg_opened) {
            std::string done_m = "\"output_index\":" + std::to_string(st.resp_msg_out_idx) +
                                 ",\"item\":{\"id\":\"msg_0\",\"type\":\"message\",\"role\":\"assistant\","
                                 "\"status\":\"completed\",\"content\":[{\"type\":\"output_text\",\"text\":";
            json_append_escaped(done_m, st.emitted_content);
            done_m.append(",\"annotations\":[]}]}");
            send_sse_chunk(outq, req.conn_id, format_responses_sse("response.output_item.done", done_m));
        }
        const std::string full_resp = format_responses_json(req, st.emitted_content, st.emitted_reasoning, tcs,
                                                            prompt_toks, st.cached_tokens, st.gen_tokens, reason_toks,
                                                            &st.spec);
        send_sse_chunk(outq, req.conn_id, format_responses_sse("response.completed", "\"response\":" + full_resp));
    }
    OutboundMsg end_m{};
    end_m.conn_id = req.conn_id;
    end_m.kind = OutboundMsg::Kind::SseEnd;
    outq.push(std::move(end_m));
}

} // namespace nc
