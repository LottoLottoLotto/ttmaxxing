// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Strict `yyjson` helpers and message / Responses-input / tool / grammar-spec parsers.
#pragma once

#include "../third_party/yyjson/yyjson.h"
#include "nc_serve_types.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace nc::serve_parse {

inline std::string val_to_raw_json(const yyjson_val *v) {
    if (!v) {
        return {};
    }
    size_t len = 0u;
    char *s = yyjson_val_write(v, 0, &len);
    if (!s) {
        return {};
    }
    std::string out(s, len);
    std::free(s);
    return out;
}

inline std::string_view req_str(yyjson_val *v, const char *name) {
    if (!v || !yyjson_is_str(v)) {
        throw RequestError(std::string("'") + name + "' must be a string");
    }
    return std::string_view(yyjson_get_str(v), yyjson_get_len(v));
}

inline bool req_bool(yyjson_val *v, const char *name) {
    if (!v || !yyjson_is_bool(v)) {
        throw RequestError(std::string("'") + name + "' must be a boolean");
    }
    return yyjson_get_bool(v);
}

inline int64_t req_int(yyjson_val *v, const char *name, int64_t lo, int64_t hi) {
    if (!v || !yyjson_is_raw(v)) {
        throw RequestError(std::string("'") + name + "' must be an integer");
    }
    const char *raw = yyjson_get_raw(v);
    const size_t len = yyjson_get_len(v);
    if (!raw || len == 0u) {
        throw RequestError(std::string("'") + name + "' must be an integer");
    }
    size_t i = (raw[0] == '-') ? 1u : 0u;
    if (i >= len) {
        throw RequestError(std::string("'") + name + "' must be an integer");
    }
    for (; i < len; ++i) {
        if (raw[i] < '0' || raw[i] > '9') {
            throw RequestError(std::string("'") + name + "' must be an integer");
        }
    }
    std::string tmp(raw, len);
    char *end = nullptr;
    errno = 0;
    const long long val = std::strtoll(tmp.c_str(), &end, 10);
    if (errno == ERANGE || end != tmp.c_str() + tmp.size() || val < lo || val > hi) {
        throw RequestError(std::string("'") + name + "' out of range");
    }
    return int64_t(val);
}

inline float req_float(yyjson_val *v, const char *name, float lo, float hi) {
    if (!v || !yyjson_is_raw(v)) {
        throw RequestError(std::string("'") + name + "' must be a number");
    }
    std::string tmp(yyjson_get_raw(v), yyjson_get_len(v));
    char *end = nullptr;
    errno = 0;
    const double val = std::strtod(tmp.c_str(), &end);
    if (errno == ERANGE || end != tmp.c_str() + tmp.size() || !std::isfinite(val) ||
        val < double(lo) || val > double(hi)) {
        throw RequestError(std::string("'") + name + "' out of range");
    }
    return float(val);
}

inline std::string validate_effort(std::string_view sv) {
    if (sv == "low" || sv == "high" || sv == "max") {
        return std::string(sv);
    }
    throw RequestError("Invalid reasoning_effort '" + std::string(sv) + "' (expected 'low', 'high', or 'max')");
}

inline void parse_content_into(yyjson_val *cv, ChatMessage &msg) {
    if (!cv || yyjson_is_null(cv)) {
        return;
    }
    if (yyjson_is_str(cv)) {
        msg.content.assign(yyjson_get_str(cv), yyjson_get_len(cv));
        return;
    }
    if (!yyjson_is_arr(cv)) {
        throw RequestError("message 'content' must be a string, array, or null");
    }
    size_t idx = 0u, max = 0u;
    yyjson_val *pv = nullptr;
    yyjson_arr_foreach(cv, idx, max, pv) {
        if (!yyjson_is_obj(pv)) {
            throw RequestError("content part must be an object");
        }
        const std::string_view ptype = req_str(yyjson_obj_get(pv, "type"), "content[].type");
        ContentPart part{};
        if (yyjson_obj_get(pv, "cache_control") != nullptr) {
            part.cache_control = true;
        }
        if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
            part.kind = ContentPart::Kind::Text;
            if (yyjson_val *tv = yyjson_obj_get(pv, "text"); tv && yyjson_is_str(tv)) {
                part.text.assign(yyjson_get_str(tv), yyjson_get_len(tv));
            }
            msg.parts.push_back(std::move(part));
        } else if (ptype == "image_url" || ptype == "input_image") {
            part.kind = ContentPart::Kind::Image;
            yyjson_val *iu = yyjson_obj_get(pv, "image_url");
            if (iu && yyjson_is_str(iu)) {
                part.image_url.assign(yyjson_get_str(iu), yyjson_get_len(iu));
            } else if (iu && yyjson_is_obj(iu)) {
                part.image_url = std::string(req_str(yyjson_obj_get(iu, "url"), "image_url.url"));
            } else if (yyjson_val *u = yyjson_obj_get(pv, "url"); u && yyjson_is_str(u)) {
                part.image_url.assign(yyjson_get_str(u), yyjson_get_len(u));
            } else {
                throw RequestError("image content part missing 'image_url'");
            }
            msg.parts.push_back(std::move(part));
        } else if (ptype == "thinking") {
            part.kind = ContentPart::Kind::Think;
            if (yyjson_val *tv = yyjson_obj_get(pv, "thinking"); tv && yyjson_is_str(tv)) {
                part.text.assign(yyjson_get_str(tv), yyjson_get_len(tv));
            } else if (yyjson_val *tv2 = yyjson_obj_get(pv, "text"); tv2 && yyjson_is_str(tv2)) {
                part.text.assign(yyjson_get_str(tv2), yyjson_get_len(tv2));
            }
            if (yyjson_val *cl = yyjson_obj_get(pv, "closed"); cl && yyjson_is_bool(cl)) {
                part.think_closed = yyjson_get_bool(cl);
            }
            msg.parts.push_back(std::move(part));
        } else {
            throw RequestError("Unsupported content part type '" + std::string(ptype) + "'");
        }
    }
}

inline void parse_chat_messages(yyjson_val *marr, std::vector<ChatMessage> &out) {
    if (!marr || !yyjson_is_arr(marr) || yyjson_arr_size(marr) == 0u) {
        throw RequestError("'messages' must be a non-empty array");
    }
    size_t idx = 0u, max = 0u;
    yyjson_val *mv = nullptr;
    yyjson_arr_foreach(marr, idx, max, mv) {
        if (!yyjson_is_obj(mv)) {
            throw RequestError("each message must be an object");
        }
        ChatMessage m{};
        m.role = std::string(req_str(yyjson_obj_get(mv, "role"), "messages[].role"));
        if (m.role != "system" && m.role != "developer" && m.role != "user" && m.role != "assistant" &&
            m.role != "tool") {
            throw RequestError("Unsupported message role '" + m.role + "'");
        }
        parse_content_into(yyjson_obj_get(mv, "content"), m);
        if (yyjson_val *nv = yyjson_obj_get(mv, "name"); nv && yyjson_is_str(nv)) {
            m.name.assign(yyjson_get_str(nv), yyjson_get_len(nv));
        }
        if (yyjson_val *tid = yyjson_obj_get(mv, "tool_call_id"); tid && yyjson_is_str(tid)) {
            m.tool_call_id.assign(yyjson_get_str(tid), yyjson_get_len(tid));
        }
        if (yyjson_val *rc = yyjson_obj_get(mv, "reasoning_content"); rc && yyjson_is_str(rc)) {
            m.reasoning_content.assign(yyjson_get_str(rc), yyjson_get_len(rc));
        }
        if (yyjson_val *pf = yyjson_obj_get(mv, "prefix"); pf && yyjson_is_bool(pf)) {
            m.prefix = yyjson_get_bool(pf);
        }
        if (yyjson_obj_get(mv, "cache_control") != nullptr) {
            m.cache_control = true;
        }
        if (yyjson_val *tcs = yyjson_obj_get(mv, "tool_calls"); tcs && !yyjson_is_null(tcs)) {
            if (!yyjson_is_arr(tcs)) {
                throw RequestError("'tool_calls' must be an array");
            }
            size_t ti = 0u, tm = 0u;
            yyjson_val *tcv = nullptr;
            yyjson_arr_foreach(tcs, ti, tm, tcv) {
                if (!yyjson_is_obj(tcv)) {
                    throw RequestError("tool_call must be an object");
                }
                ToolCall tc{};
                if (yyjson_val *idv = yyjson_obj_get(tcv, "id"); idv && yyjson_is_str(idv)) {
                    tc.id.assign(yyjson_get_str(idv), yyjson_get_len(idv));
                }
                yyjson_val *fn = yyjson_obj_get(tcv, "function");
                yyjson_val *src = (fn && yyjson_is_obj(fn)) ? fn : tcv;
                tc.name = std::string(req_str(yyjson_obj_get(src, "name"), "tool_calls[].function.name"));
                yyjson_val *av = yyjson_obj_get(src, "arguments");
                if (av && yyjson_is_str(av)) {
                    tc.arguments_json.assign(yyjson_get_str(av), yyjson_get_len(av));
                } else if (av && !yyjson_is_null(av)) {
                    tc.arguments_json = val_to_raw_json(av);
                } else {
                    tc.arguments_json = "{}";
                }
                m.tool_calls.push_back(std::move(tc));
            }
        }
        out.push_back(std::move(m));
    }
}

inline void parse_responses_input(yyjson_val *root, std::vector<ChatMessage> &out) {
    if (yyjson_val *inst = yyjson_obj_get(root, "instructions"); inst && !yyjson_is_null(inst)) {
        ChatMessage sys{};
        sys.role = "system";
        sys.content = std::string(req_str(inst, "instructions"));
        out.push_back(std::move(sys));
    }
    yyjson_val *inp = yyjson_obj_get(root, "input");
    if (!inp) {
        throw RequestError("'input' is required for /v1/responses");
    }
    if (yyjson_is_str(inp)) {
        ChatMessage u{};
        u.role = "user";
        u.content.assign(yyjson_get_str(inp), yyjson_get_len(inp));
        out.push_back(std::move(u));
        return;
    }
    if (!yyjson_is_arr(inp) || yyjson_arr_size(inp) == 0u) {
        throw RequestError("'input' must be a string or non-empty array");
    }
    size_t idx = 0u, max = 0u;
    yyjson_val *iv = nullptr;
    yyjson_arr_foreach(inp, idx, max, iv) {
        if (!yyjson_is_obj(iv)) {
            throw RequestError("input item must be an object");
        }
        yyjson_val *tv = yyjson_obj_get(iv, "type");
        const std::string_view itype = (tv && yyjson_is_str(tv)) ? std::string_view(yyjson_get_str(tv), yyjson_get_len(tv)) : "";
        if (itype == "function_call") {
            ToolCall tc{};
            if (yyjson_val *cid = yyjson_obj_get(iv, "call_id"); cid && yyjson_is_str(cid)) {
                tc.id.assign(yyjson_get_str(cid), yyjson_get_len(cid));
            } else if (yyjson_val *idv = yyjson_obj_get(iv, "id"); idv && yyjson_is_str(idv)) {
                tc.id.assign(yyjson_get_str(idv), yyjson_get_len(idv));
            }
            tc.name = std::string(req_str(yyjson_obj_get(iv, "name"), "input[].name"));
            yyjson_val *av = yyjson_obj_get(iv, "arguments");
            tc.arguments_json = (av && yyjson_is_str(av)) ? std::string(yyjson_get_str(av), yyjson_get_len(av))
                                                          : (av ? val_to_raw_json(av) : std::string("{}"));
            if (!out.empty() && out.back().role == "assistant") {
                out.back().tool_calls.push_back(std::move(tc));
            } else {
                ChatMessage am{};
                am.role = "assistant";
                am.tool_calls.push_back(std::move(tc));
                out.push_back(std::move(am));
            }
        } else if (itype == "function_call_output") {
            ChatMessage tm{};
            tm.role = "tool";
            if (yyjson_val *cid = yyjson_obj_get(iv, "call_id"); cid && yyjson_is_str(cid)) {
                tm.tool_call_id.assign(yyjson_get_str(cid), yyjson_get_len(cid));
            }
            yyjson_val *ov = yyjson_obj_get(iv, "output");
            tm.content = (ov && yyjson_is_str(ov)) ? std::string(yyjson_get_str(ov), yyjson_get_len(ov))
                                                   : (ov ? val_to_raw_json(ov) : std::string{});
            out.push_back(std::move(tm));
        } else {
            ChatMessage m{};
            m.role = std::string(req_str(yyjson_obj_get(iv, "role"), "input[].role"));
            parse_content_into(yyjson_obj_get(iv, "content"), m);
            out.push_back(std::move(m));
        }
    }
}

} // namespace nc::serve_parse
