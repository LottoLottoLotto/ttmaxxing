// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exact OpenAI-compatible JSON & SSE serializers for `/health`, `/v1/models`,
// `/v1/chat/completions`, `/v1/completions`, and `/v1/responses`.
#pragma once

#include "nc_serve_http.h"
#include "nc_serve_types.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

namespace nc {

inline void json_append_escaped(std::string &out, std::string_view raw) {
    const std::string sv = serve::sanitize_utf8_str(raw);
    out.push_back('"');
    for (unsigned char c : sv) {
        switch (c) {
        case '"': out.append("\\\""); break;
        case '\\': out.append("\\\\"); break;
        case '\b': out.append("\\b"); break;
        case '\f': out.append("\\f"); break;
        case '\n': out.append("\\n"); break;
        case '\r': out.append("\\r"); break;
        case '\t': out.append("\\t"); break;
        default:
            if (c < 0x20u) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                out.append(buf);
            } else {
                out.push_back(char(c));
            }
            break;
        }
    }
    out.push_back('"');
}

inline void json_append_float(std::string &out, float v) {
    if (!std::isfinite(v)) {
        out.append("0.0");
        return;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", double(v));
    out.append(buf);
}

inline void json_append_bytes_arr(std::string &out, std::string_view raw) {
    out.push_back('[');
    for (size_t i = 0u; i < raw.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        out.append(std::to_string(unsigned(static_cast<unsigned char>(raw[i]))));
    }
    out.push_back(']');
}

inline std::string format_health_json(const ServeHealthSnapshot &h) {
    const uint32_t queued = h.queued_requests.load(std::memory_order_relaxed);
    const uint32_t snaps = h.prefix_snaps.load(std::memory_order_relaxed);
    const bool is_faulted = h.faulted.load(std::memory_order_acquire);
    const bool is_ready = !is_faulted && h.ready.load(std::memory_order_acquire);
    std::string out = "{\"status\":\"";
    out.append(is_faulted ? "error" : (is_ready ? "ok" : "loading"));
    out.append("\",\"ready\":");
    out.append(is_ready ? "true" : "false");
    out.append(",\"faulted\":");
    out.append(is_faulted ? "true" : "false");
    if (is_faulted) {
        out.append(",\"error\":");
        json_append_escaped(out, h.get_fault_reason());
    }
    out.append(",\"model\":");
    json_append_escaped(out, h.model);
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  ",\"kv_active_pages\":%u,\"kv_free_pages\":%u,\"kv_cached_pages\":%u,"
                  "\"kv_total_pages\":%u,\"active_slots\":%u,\"max_slots\":%u,\"queued_requests\":%u,"
                  "\"queued\":%u,\"prefix_snaps\":%u,\"prefix_cache_entries\":%u,\"idle_stage\":%d}",
                  h.kv_active_pages.load(std::memory_order_relaxed),
                  h.kv_free_pages.load(std::memory_order_relaxed),
                  h.kv_cached_pages.load(std::memory_order_relaxed),
                  h.kv_total_pages.load(std::memory_order_relaxed),
                  h.active_slots.load(std::memory_order_relaxed),
                  h.max_slots.load(std::memory_order_relaxed),
                  queued, queued, snaps, snaps,
                  h.idle_stage.load(std::memory_order_relaxed));
    out.append(buf);
    return out;
}

inline std::string format_models_json(const std::string &model_id, int64_t created_unix) {
    std::string out = "{\"object\":\"list\",\"data\":[{\"id\":";
    json_append_escaped(out, model_id);
    out.append(",\"object\":\"model\",\"created\":");
    out.append(std::to_string(created_unix > 0 ? created_unix : 1700000000LL));
    out.append(",\"owned_by\":\"mistralai\"}]}");
    return out;
}

struct SpecUsageTelemetry {
    uint32_t verify_steps = 0u;
    uint32_t draft_attempts[3] = {0u, 0u, 0u};
    uint32_t draft_accepted[3] = {0u, 0u, 0u};
};

inline void append_usage_json(std::string &out, uint32_t prompt_toks, uint32_t cached_toks, uint32_t comp_toks,
                              uint32_t reason_toks, bool responses_names = false,
                              const SpecUsageTelemetry *spec = nullptr) {
    out.append(responses_names ? "{\"input_tokens\":" : "{\"prompt_tokens\":");
    out.append(std::to_string(prompt_toks));
    out.append(responses_names ? ",\"output_tokens\":" : ",\"completion_tokens\":");
    out.append(std::to_string(comp_toks));
    out.append(",\"total_tokens\":");
    out.append(std::to_string(prompt_toks + comp_toks));
    out.append(responses_names ? ",\"input_tokens_details\":{\"cached_tokens\":"
                               : ",\"prompt_tokens_details\":{\"cached_tokens\":");
    out.append(std::to_string(cached_toks));
    out.append(responses_names ? "},\"output_tokens_details\":{\"reasoning_tokens\":"
                               : "},\"completion_tokens_details\":{\"reasoning_tokens\":");
    out.append(std::to_string(reason_toks));
    out.push_back('}');
    if (spec != nullptr && spec->verify_steps > 0u) {
        out.append(",\"spec_verify_steps\":");
        out.append(std::to_string(spec->verify_steps));
        char tbuf[32];
        std::snprintf(tbuf, sizeof(tbuf), ",\"spec_tau\":%.4f", double(comp_toks) / double(spec->verify_steps));
        out.append(tbuf);
        if (spec->draft_attempts[0] > 0u) {
            char pbuf[160];
            std::snprintf(pbuf, sizeof(pbuf),
                          ",\"spec_draft_attempts\":[%u,%u,%u],\"spec_draft_accepted\":[%u,%u,%u]",
                          spec->draft_attempts[0], spec->draft_attempts[1], spec->draft_attempts[2],
                          spec->draft_accepted[0], spec->draft_accepted[1], spec->draft_accepted[2]);
            out.append(pbuf);
        }
    }
    out.push_back('}');
}

inline void append_chat_logprobs_json(std::string &out, const std::vector<TokenLogprob> &lps) {
    out.append("{\"content\":[");
    for (size_t i = 0u; i < lps.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        out.append("{\"token\":");
        json_append_escaped(out, lps[i].raw_bytes);
        out.append(",\"logprob\":");
        json_append_float(out, lps[i].logprob);
        out.append(",\"bytes\":");
        json_append_bytes_arr(out, lps[i].raw_bytes);
        out.append(",\"top_logprobs\":[");
        for (size_t j = 0u; j < lps[i].top.size(); ++j) {
            if (j > 0u) {
                out.push_back(',');
            }
            out.append("{\"token\":");
            json_append_escaped(out, lps[i].top[j].raw_bytes);
            out.append(",\"logprob\":");
            json_append_float(out, lps[i].top[j].logprob);
            out.append(",\"bytes\":");
            json_append_bytes_arr(out, lps[i].top[j].raw_bytes);
            out.push_back('}');
        }
        out.append("]}");
    }
    out.append("]}");
}

inline void append_cmpl_logprobs_json(std::string &out, const std::vector<TokenLogprob> &lps) {
    out.append("{\"tokens\":[");
    for (size_t i = 0u; i < lps.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        json_append_escaped(out, lps[i].raw_bytes);
    }
    out.append("],\"token_logprobs\":[");
    for (size_t i = 0u; i < lps.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        json_append_float(out, lps[i].logprob);
    }
    out.append("],\"top_logprobs\":[");
    for (size_t i = 0u; i < lps.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        out.push_back('{');
        for (size_t j = 0u; j < lps[i].top.size(); ++j) {
            if (j > 0u) {
                out.push_back(',');
            }
            json_append_escaped(out, lps[i].top[j].raw_bytes);
            out.push_back(':');
            json_append_float(out, lps[i].top[j].logprob);
        }
        out.push_back('}');
    }
    out.append("],\"text_offset\":[");
    size_t off = 0u;
    for (size_t i = 0u; i < lps.size(); ++i) {
        if (i > 0u) {
            out.push_back(',');
        }
        out.append(std::to_string(off));
        off += serve::sanitize_utf8_str(lps[i].raw_bytes).size();
    }
    out.append("]}");
}

inline std::string format_chat_response_json(const ServeRequest &req, const std::string &content,
                                             const std::string &reasoning, const std::vector<ToolCall> &tool_calls,
                                             const std::string &finish_reason, const std::vector<TokenLogprob> &lps,
                                             uint32_t prompt_toks, uint32_t cached_toks, uint32_t comp_toks,
                                             uint32_t reason_toks, const SpecUsageTelemetry *spec = nullptr) {
    std::string out;
    out.reserve(512u + content.size() + reasoning.size());
    out.append("{\"id\":");
    json_append_escaped(out, req.req_id);
    out.append(",\"object\":\"chat.completion\",\"created\":");
    out.append(std::to_string(req.created_unix));
    out.append(",\"model\":");
    json_append_escaped(out, req.model);
    out.append(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (content.empty() && !tool_calls.empty()) {
        out.append("null");
    } else {
        json_append_escaped(out, content);
    }
    if (!reasoning.empty()) {
        out.append(",\"reasoning_content\":");
        json_append_escaped(out, reasoning);
    }
    if (!tool_calls.empty()) {
        out.append(",\"tool_calls\":[");
        for (size_t i = 0u; i < tool_calls.size(); ++i) {
            if (i > 0u) {
                out.push_back(',');
            }
            out.append("{\"id\":");
            json_append_escaped(out, tool_calls[i].id);
            out.append(",\"type\":\"function\",\"function\":{\"name\":");
            json_append_escaped(out, tool_calls[i].name);
            out.append(",\"arguments\":");
            json_append_escaped(out, tool_calls[i].arguments_json);
            out.append("}}");
        }
        out.push_back(']');
    }
    out.append("},\"logprobs\":");
    if (req.want_logprobs) {
        append_chat_logprobs_json(out, lps);
    } else {
        out.append("null");
    }
    out.append(",\"finish_reason\":");
    json_append_escaped(out, finish_reason);
    out.append("}],\"usage\":");
    append_usage_json(out, prompt_toks, cached_toks, comp_toks, reason_toks, false, spec);
    out.push_back('}');
    return out;
}

inline std::string format_chat_sse_chunk(const ServeRequest &req, bool include_role, std::string_view content_delta,
                                         std::string_view reasoning_delta, const NcStreamDelta *tool_d,
                                         const TokenLogprob *lp, const char *finish_reason) {
    std::string out = "data: {\"id\":";
    json_append_escaped(out, req.req_id);
    out.append(",\"object\":\"chat.completion.chunk\",\"created\":");
    out.append(std::to_string(req.created_unix));
    out.append(",\"model\":");
    json_append_escaped(out, req.model);
    out.append(",\"choices\":[{\"index\":0,\"delta\":{");
    bool first = true;
    auto sep = [&]() {
        if (!first) {
            out.push_back(',');
        }
        first = false;
    };
    if (include_role) {
        sep();
        out.append("\"role\":\"assistant\"");
    }
    if (!reasoning_delta.empty()) {
        sep();
        out.append("\"reasoning_content\":");
        json_append_escaped(out, reasoning_delta);
    }
    if (!content_delta.empty()) {
        sep();
        out.append("\"content\":");
        json_append_escaped(out, content_delta);
    }
    if (tool_d && tool_d->has_tool_delta) {
        sep();
        out.append("\"tool_calls\":[{\"index\":");
        out.append(std::to_string(tool_d->tool_index));
        if (!tool_d->tool_id.empty()) {
            out.append(",\"id\":");
            json_append_escaped(out, tool_d->tool_id);
            out.append(",\"type\":\"function\"");
        }
        out.append(",\"function\":{");
        bool f2 = true;
        if (!tool_d->tool_name.empty()) {
            out.append("\"name\":");
            json_append_escaped(out, tool_d->tool_name);
            f2 = false;
        }
        if (!tool_d->tool_args_delta.empty() || f2) {
            if (!f2) {
                out.push_back(',');
            }
            out.append("\"arguments\":");
            json_append_escaped(out, tool_d->tool_args_delta);
        }
        out.append("}}]");
    }
    out.append("},\"logprobs\":");
    if (req.want_logprobs && lp != nullptr) {
        std::vector<TokenLogprob> one{*lp};
        append_chat_logprobs_json(out, one);
    } else {
        out.append("null");
    }
    out.append(",\"finish_reason\":");
    if (finish_reason != nullptr) {
        json_append_escaped(out, finish_reason);
    } else {
        out.append("null");
    }
    out.append("}]}\n\n");
    return out;
}

inline std::string format_chat_sse_usage(const ServeRequest &req, uint32_t prompt_toks, uint32_t cached_toks,
                                         uint32_t comp_toks, uint32_t reason_toks,
                                         const SpecUsageTelemetry *spec = nullptr) {
    std::string out = "data: {\"id\":";
    json_append_escaped(out, req.req_id);
    out.append(",\"object\":\"chat.completion.chunk\",\"created\":");
    out.append(std::to_string(req.created_unix));
    out.append(",\"model\":");
    json_append_escaped(out, req.model);
    out.append(",\"choices\":[],\"usage\":");
    append_usage_json(out, prompt_toks, cached_toks, comp_toks, reason_toks, false, spec);
    out.append("}\n\n");
    return out;
}

inline std::string format_cmpl_response_json(const ServeRequest &req, const std::string &text,
                                             const std::string &finish_reason, const std::vector<TokenLogprob> &lps,
                                             uint32_t prompt_toks, uint32_t cached_toks, uint32_t comp_toks,
                                             const SpecUsageTelemetry *spec = nullptr) {
    std::string out = "{\"id\":";
    json_append_escaped(out, req.req_id);
    out.append(",\"object\":\"text_completion\",\"created\":");
    out.append(std::to_string(req.created_unix));
    out.append(",\"model\":");
    json_append_escaped(out, req.model);
    out.append(",\"choices\":[{\"index\":0,\"text\":");
    json_append_escaped(out, req.echo ? (req.raw_prompt + text) : text);
    out.append(",\"logprobs\":");
    if (req.want_logprobs) {
        append_cmpl_logprobs_json(out, lps);
    } else {
        out.append("null");
    }
    out.append(",\"finish_reason\":");
    json_append_escaped(out, finish_reason);
    out.append("}],\"usage\":");
    append_usage_json(out, prompt_toks, cached_toks, comp_toks, 0u, false, spec);
    out.push_back('}');
    return out;
}

inline std::string format_cmpl_sse_chunk(const ServeRequest &req, std::string_view text_delta, const TokenLogprob *lp,
                                         const char *finish_reason) {
    std::string out = "data: {\"id\":";
    json_append_escaped(out, req.req_id);
    out.append(",\"object\":\"text_completion\",\"created\":");
    out.append(std::to_string(req.created_unix));
    out.append(",\"model\":");
    json_append_escaped(out, req.model);
    out.append(",\"choices\":[{\"index\":0,\"text\":");
    json_append_escaped(out, text_delta);
    out.append(",\"logprobs\":");
    if (req.want_logprobs && lp != nullptr) {
        std::vector<TokenLogprob> one{*lp};
        append_cmpl_logprobs_json(out, one);
    } else {
        out.append("null");
    }
    out.append(",\"finish_reason\":");
    if (finish_reason != nullptr) {
        json_append_escaped(out, finish_reason);
    } else {
        out.append("null");
    }
    out.append("}]}\n\n");
    return out;
}

inline std::string format_responses_json(const ServeRequest &req, const std::string &content,
                                         const std::string &reasoning, const std::vector<ToolCall> &tool_calls,
                                         uint32_t prompt_toks, uint32_t cached_toks, uint32_t comp_toks,
                                         uint32_t reason_toks, const SpecUsageTelemetry *spec = nullptr) {
    std::string out = "{\"id\":";
    json_append_escaped(out, req.req_id);
    out.append(",\"object\":\"response\",\"created_at\":");
    out.append(std::to_string(req.created_unix));
    out.append(",\"status\":\"completed\",\"model\":");
    json_append_escaped(out, req.model);
    out.append(",\"output\":[");
    bool first = true;
    if (!reasoning.empty()) {
        out.append("{\"id\":\"rs_0\",\"type\":\"reasoning\",\"status\":\"completed\","
                   "\"summary\":[{\"type\":\"summary_text\",\"text\":");
        json_append_escaped(out, reasoning);
        out.append("}]}");
        first = false;
    }
    if (!content.empty() || tool_calls.empty()) {
        if (!first) {
            out.push_back(',');
        }
        out.append("{\"id\":\"msg_0\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\","
                   "\"content\":[{\"type\":\"output_text\",\"text\":");
        json_append_escaped(out, content);
        out.append(",\"annotations\":[]}]}");
        first = false;
    }
    for (size_t i = 0u; i < tool_calls.size(); ++i) {
        if (!first) {
            out.push_back(',');
        }
        out.append("{\"id\":\"fc_");
        out.append(std::to_string(i));
        out.append("\",\"type\":\"function_call\",\"call_id\":");
        json_append_escaped(out, tool_calls[i].id);
        out.append(",\"name\":");
        json_append_escaped(out, tool_calls[i].name);
        out.append(",\"arguments\":");
        json_append_escaped(out, tool_calls[i].arguments_json);
        out.append(",\"status\":\"completed\"}");
        first = false;
    }
    out.append("],\"output_text\":");
    json_append_escaped(out, content);
    out.append(",\"usage\":");
    append_usage_json(out, prompt_toks, cached_toks, comp_toks, reason_toks, true, spec);
    out.push_back('}');
    return out;
}

inline std::string format_responses_sse(std::string_view ev_type, std::string_view body_fields) {
    std::string out = "event: ";
    out.append(ev_type);
    out.append("\ndata: {\"type\":");
    json_append_escaped(out, ev_type);
    if (!body_fields.empty()) {
        out.push_back(',');
        out.append(body_fields);
    }
    out.append("}\n\n");
    return out;
}

} // namespace nc
