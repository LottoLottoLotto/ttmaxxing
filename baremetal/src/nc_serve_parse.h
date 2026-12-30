// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Strict OpenAI-compatible request parser (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`).
#pragma once

#include "nc_serve_parse_msg.h"

namespace nc {

inline void parse_tools_and_grammar(yyjson_val *root, EndpointKind ep, NcGrammarCache &gcache, ServeRequest &out) {
    using namespace serve_parse;
    if (yyjson_val *ptc = yyjson_obj_get(root, "parallel_tool_calls"); ptc && !yyjson_is_null(ptc)) {
        out.parallel_tool_calls = req_bool(ptc, "parallel_tool_calls");
    }
    if (yyjson_val *tarr = yyjson_obj_get(root, "tools"); tarr && !yyjson_is_null(tarr)) {
        if (!yyjson_is_arr(tarr)) {
            throw RequestError("'tools' must be an array");
        }
        size_t idx = 0u, max = 0u;
        yyjson_val *tv = nullptr;
        yyjson_arr_foreach(tarr, idx, max, tv) {
            if (!yyjson_is_obj(tv)) {
                throw RequestError("tool entry must be an object");
            }
            ToolSpec ts{};
            yyjson_val *fn = yyjson_obj_get(tv, "function");
            yyjson_val *src = (fn && yyjson_is_obj(fn)) ? fn : tv;
            ts.name = std::string(req_str(yyjson_obj_get(src, "name"), "tools[].name"));
            if (ts.name.empty()) {
                throw RequestError("tool name must be non-empty");
            }
            if (yyjson_val *dv = yyjson_obj_get(src, "description"); dv && yyjson_is_str(dv)) {
                ts.description.assign(yyjson_get_str(dv), yyjson_get_len(dv));
                ts.has_description = true;
            }
            if (yyjson_val *pv = yyjson_obj_get(src, "parameters"); pv && !yyjson_is_null(pv)) {
                if (!yyjson_is_obj(pv)) {
                    throw RequestError("tool 'parameters' must be a JSON object");
                }
                ts.parameters_json = val_to_raw_json(pv);
                ts.has_parameters = true;
            }
            out.tools.push_back(std::move(ts));
        }
    }
    out.has_tools = !out.tools.empty();

    // Parse response_format (Chat) or text.format (Responses)
    yyjson_val *rf = yyjson_obj_get(root, "response_format");
    if (!rf && ep == EndpointKind::Responses) {
        if (yyjson_val *tx = yyjson_obj_get(root, "text"); tx && yyjson_is_obj(tx)) {
            rf = yyjson_obj_get(tx, "format");
        }
    }
    if (rf && !yyjson_is_null(rf)) {
        if (!yyjson_is_obj(rf)) {
            throw RequestError("'response_format' must be an object");
        }
        const std::string_view rtype = req_str(yyjson_obj_get(rf, "type"), "response_format.type");
        if (rtype == "json_object") {
            out.template_opts.has_json_schema = true;
            out.template_opts.json_schema_json.clear();
            out.grammar_spec.mode = GrammarMode::JsonResponse;
            out.grammar_spec.program = gcache.compile_json_schema("");
        } else if (rtype == "json_schema") {
            yyjson_val *js = yyjson_obj_get(rf, "json_schema");
            yyjson_val *sv = (js && yyjson_is_obj(js)) ? yyjson_obj_get(js, "schema") : yyjson_obj_get(rf, "schema");
            if (!sv || !yyjson_is_obj(sv)) {
                throw RequestError("response_format json_schema requires 'schema' object");
            }
            const std::string schema_str = val_to_raw_json(sv);
            out.template_opts.has_json_schema = true;
            out.template_opts.json_schema_json = schema_str;
            out.grammar_spec.mode = GrammarMode::JsonResponse;
            out.grammar_spec.program = gcache.compile_json_schema(schema_str);
        } else if (rtype != "text") {
            throw RequestError("Unsupported response_format type '" + std::string(rtype) + "'");
        }
    }

    // Parse tool_choice
    out.grammar_spec.allow_think = true;
    out.grammar_spec.parallel_tool_calls = out.parallel_tool_calls;
    yyjson_val *tc = yyjson_obj_get(root, "tool_choice");
    auto populate_all_tools = [&]() {
        out.grammar_spec.tool_names.clear();
        out.grammar_spec.tool_schemas.clear();
        for (const auto &t : out.tools) {
            out.grammar_spec.tool_names.push_back(t.name);
            out.grammar_spec.tool_schemas.push_back(t.parameters_json);
        }
    };
    if (!tc || yyjson_is_null(tc)) {
        if (out.has_tools && out.grammar_spec.mode == GrammarMode::None) {
            out.grammar_spec.mode = GrammarMode::ToolAuto;
            populate_all_tools();
        }
        return;
    }
    if (yyjson_is_str(tc)) {
        const std::string_view sv(yyjson_get_str(tc), yyjson_get_len(tc));
        if (sv == "none") {
            out.grammar_spec.mode = GrammarMode::ToolChoiceNone;
        } else if (sv == "auto") {
            if (out.has_tools && out.grammar_spec.mode == GrammarMode::None) {
                out.grammar_spec.mode = GrammarMode::ToolAuto;
                populate_all_tools();
            }
        } else if (sv == "required") {
            if (!out.has_tools) {
                throw RequestError("tool_choice='required' requires non-empty 'tools'");
            }
            out.grammar_spec.mode = GrammarMode::ToolRequired;
            populate_all_tools();
            out.grammar_spec.tool_programs.clear();
            for (const auto &s : out.grammar_spec.tool_schemas) {
                out.grammar_spec.tool_programs.push_back(gcache.compile_tool_args_schema(s, true));
            }
        } else {
            throw RequestError("Invalid tool_choice '" + std::string(sv) + "'");
        }
        return;
    }
    if (!yyjson_is_obj(tc)) {
        throw RequestError("'tool_choice' must be a string or object");
    }
    yyjson_val *fn = yyjson_obj_get(tc, "function");
    yyjson_val *src = (fn && yyjson_is_obj(fn)) ? fn : tc;
    const std::string target_name(req_str(yyjson_obj_get(src, "name"), "tool_choice.function.name"));
    const ToolSpec *found = nullptr;
    for (const auto &t : out.tools) {
        if (t.name == target_name) {
            found = &t;
            break;
        }
    }
    if (!found) {
        throw RequestError("tool_choice names unknown tool '" + target_name + "'");
    }
    out.grammar_spec.mode = GrammarMode::ToolRequired;
    out.grammar_spec.parallel_tool_calls = false; // Named forced tool emits exactly 1 call
    out.grammar_spec.tool_names = {found->name};
    out.grammar_spec.tool_schemas = {found->parameters_json};
    out.grammar_spec.tool_programs = {gcache.compile_tool_args_schema(found->parameters_json, true)};
}

inline void parse_serve_request(EndpointKind ep, std::string_view body, const std::string &default_model,
                                NcGrammarCache &gcache, ServeRequest &out) {
    using namespace serve_parse;
    out.endpoint = ep;
    out.model = default_model;
    out.created_unix = int64_t(std::time(nullptr));
    out.sampling = NcSamplingParams{};
    out.sampling.temperature = 1.0f;
    out.sampling.top_p = 1.0f;
    out.sampling.min_p = 0.0f;
    out.sampling.top_k = 0u;

    yyjson_read_err err{};
    yyjson_doc *doc =
        yyjson_read_opts(const_cast<char *>(body.data()), body.size(), YYJSON_READ_NUMBER_AS_RAW, nullptr, &err);
    if (!doc) {
        throw RequestError(std::string("Invalid JSON body: ") + (err.msg ? err.msg : "parse error"));
    }
    struct DocGuard {
        yyjson_doc *d;
        ~DocGuard() { yyjson_doc_free(d); }
    } guard{doc};

    yyjson_val *root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw RequestError("Request JSON root must be an object");
    }

    if (yyjson_val *mv = yyjson_obj_get(root, "model"); mv && !yyjson_is_null(mv)) {
        out.model = std::string(req_str(mv, "model"));
    }
    if (yyjson_val *sv = yyjson_obj_get(root, "stream"); sv && !yyjson_is_null(sv)) {
        out.stream = req_bool(sv, "stream");
    }
    if (yyjson_val *so = yyjson_obj_get(root, "stream_options"); so && !yyjson_is_null(so)) {
        if (!yyjson_is_obj(so)) {
            throw RequestError("'stream_options' must be an object");
        }
        if (yyjson_val *iu = yyjson_obj_get(so, "include_usage"); iu && !yyjson_is_null(iu)) {
            out.include_usage = req_bool(iu, "stream_options.include_usage");
        }
    }
    if (yyjson_val *mt = yyjson_obj_get(root, "max_tokens"); mt && !yyjson_is_null(mt)) {
        out.max_tokens = uint32_t(req_int(mt, "max_tokens", 1, 1048576));
    }
    if (yyjson_val *mct = yyjson_obj_get(root, "max_completion_tokens"); mct && !yyjson_is_null(mct)) {
        out.max_tokens = uint32_t(req_int(mct, "max_completion_tokens", 1, 1048576));
    }
    if (yyjson_val *mot = yyjson_obj_get(root, "max_output_tokens"); mot && !yyjson_is_null(mot)) {
        out.max_tokens = uint32_t(req_int(mot, "max_output_tokens", 1, 1048576));
    }
    if (yyjson_val *tv = yyjson_obj_get(root, "temperature"); tv && !yyjson_is_null(tv)) {
        out.sampling.temperature = req_float(tv, "temperature", 0.0f, 100.0f);
    }
    if (yyjson_val *tp = yyjson_obj_get(root, "top_p"); tp && !yyjson_is_null(tp)) {
        out.sampling.top_p = req_float(tp, "top_p", 1e-6f, 1.0f);
    }
    if (yyjson_val *mp = yyjson_obj_get(root, "min_p"); mp && !yyjson_is_null(mp)) {
        out.sampling.min_p = req_float(mp, "min_p", 0.0f, 1.0f);
    }
    if (yyjson_val *tk = yyjson_obj_get(root, "top_k"); tk && !yyjson_is_null(tk)) {
        out.sampling.top_k = uint32_t(req_int(tk, "top_k", 0, 262144));
    }
    if (yyjson_val *sd = yyjson_obj_get(root, "seed"); sd && !yyjson_is_null(sd)) {
        if (!yyjson_is_raw(sd)) {
            throw RequestError("'seed' must be an integer");
        }
        const std::string_view raw(yyjson_get_raw(sd), yyjson_get_len(sd));
        size_t i = (!raw.empty() && raw[0] == '-') ? 1u : 0u;
        if (i >= raw.size()) {
            throw RequestError("'seed' must be an integer");
        }
        for (; i < raw.size(); ++i) {
            if (raw[i] < '0' || raw[i] > '9') {
                throw RequestError("'seed' must be an integer");
            }
        }
        out.has_seed = true;
        out.sampling.seed = hash_seed_str(raw);
    } else {
        out.has_seed = false;
        out.sampling.seed = draw_csprng_seed();
    }
    if (yyjson_val *rp = yyjson_obj_get(root, "repetition_penalty"); rp && !yyjson_is_null(rp)) {
        out.repetition_penalty = req_float(rp, "repetition_penalty", 1e-3f, 10.0f);
    }
    if (yyjson_val *pp = yyjson_obj_get(root, "presence_penalty"); pp && !yyjson_is_null(pp)) {
        out.presence_penalty = req_float(pp, "presence_penalty", -2.0f, 2.0f);
    }
    if (yyjson_val *fp = yyjson_obj_get(root, "frequency_penalty"); fp && !yyjson_is_null(fp)) {
        out.frequency_penalty = req_float(fp, "frequency_penalty", -2.0f, 2.0f);
    }
    if (yyjson_val *ie = yyjson_obj_get(root, "ignore_eos"); ie && !yyjson_is_null(ie)) {
        out.ignore_eos = req_bool(ie, "ignore_eos");
    }
    if (yyjson_val *st = yyjson_obj_get(root, "stop"); st && !yyjson_is_null(st)) {
        if (yyjson_is_str(st)) {
            out.stop_seqs.emplace_back(yyjson_get_str(st), yyjson_get_len(st));
        } else if (yyjson_is_arr(st)) {
            if (yyjson_arr_size(st) > 16u) {
                throw RequestError("'stop' supports at most 16 sequences");
            }
            size_t idx = 0u, max = 0u;
            yyjson_val *sv = nullptr;
            yyjson_arr_foreach(st, idx, max, sv) {
                out.stop_seqs.emplace_back(req_str(sv, "stop[]"));
            }
        } else {
            throw RequestError("'stop' must be a string or array of strings");
        }
    }
    if (yyjson_val *lp = yyjson_obj_get(root, "logprobs"); lp && !yyjson_is_null(lp)) {
        if (ep == EndpointKind::Completions) {
            if (yyjson_is_bool(lp)) {
                out.want_logprobs = yyjson_get_bool(lp);
                out.top_logprobs = out.want_logprobs ? 1u : 0u;
            } else {
                const int64_t n = req_int(lp, "logprobs", 0, 5);
                out.want_logprobs = (n > 0);
                out.top_logprobs = uint32_t(n);
            }
        } else {
            out.want_logprobs = req_bool(lp, "logprobs");
        }
    }
    if (yyjson_val *tlp = yyjson_obj_get(root, "top_logprobs"); tlp && !yyjson_is_null(tlp)) {
        out.top_logprobs = uint32_t(req_int(tlp, "top_logprobs", 0, 20));
        if (out.top_logprobs > 0u) {
            out.want_logprobs = true;
        }
    }

    // Reasoning effort & Mistral tokenizer parity:
    //   - `chat_template` / `chat_template_kwargs` are unsupported for Mistral tokenizers (HTTP 400).
    //   - NemoChonk-Nano-95B is always-thinking by design (`tekken.json` model_settings_builder):
    //     `reasoning_effort` strictly accepts "low", "high", "max" (or null/omitted -> "high");
    //     disabling reasoning (`reasoning: {"enabled": false}`) returns HTTP 400.
    out.template_opts.reasoning_effort = "high";
    if (yyjson_val *ct = yyjson_obj_get(root, "chat_template"); ct && !yyjson_is_null(ct)) {
        throw RequestError(
            "chat_template / chat_template_kwargs is not supported for Mistral tokenizers; use reasoning_effort (low, high, or max)");
    }
    if (yyjson_val *ctk = yyjson_obj_get(root, "chat_template_kwargs"); ctk && !yyjson_is_null(ctk)) {
        throw RequestError(
            "chat_template / chat_template_kwargs is not supported for Mistral tokenizers; use reasoning_effort (low, high, or max)");
    }
    if (yyjson_val *ro = yyjson_obj_get(root, "reasoning"); ro && !yyjson_is_null(ro)) {
        if (!yyjson_is_obj(ro)) {
            throw RequestError("'reasoning' must be an object");
        }
        if (yyjson_val *en = yyjson_obj_get(ro, "enabled"); en && !yyjson_is_null(en)) {
            if (!req_bool(en, "reasoning.enabled")) {
                throw RequestError(
                    "Disabling reasoning is not supported by this model; use reasoning_effort (low, high, or max)");
            }
        }
        if (yyjson_val *ef = yyjson_obj_get(ro, "effort"); ef && !yyjson_is_null(ef)) {
            out.template_opts.reasoning_effort = validate_effort(req_str(ef, "reasoning.effort"));
        }
    }
    if (yyjson_val *re = yyjson_obj_get(root, "reasoning_effort"); re && !yyjson_is_null(re)) {
        out.template_opts.reasoning_effort = validate_effort(req_str(re, "reasoning_effort"));
    }

    if (ep == EndpointKind::Completions) {
        yyjson_val *pr = yyjson_obj_get(root, "prompt");
        if (pr && yyjson_is_str(pr)) {
            out.raw_prompt.assign(yyjson_get_str(pr), yyjson_get_len(pr));
        } else if (pr && yyjson_is_arr(pr) && yyjson_arr_size(pr) == 1u) {
            out.raw_prompt = std::string(req_str(yyjson_arr_get_first(pr), "prompt[0]"));
        } else {
            throw RequestError("'prompt' must be a string");
        }
        if (yyjson_val *ec = yyjson_obj_get(root, "echo"); ec && !yyjson_is_null(ec)) {
            out.echo = req_bool(ec, "echo");
        }
        return;
    }

    if (ep == EndpointKind::ChatCompletions) {
        parse_chat_messages(yyjson_obj_get(root, "messages"), out.messages);
    } else {
        parse_responses_input(root, out.messages);
    }
    parse_tools_and_grammar(root, ep, gcache, out);
}

} // namespace nc
