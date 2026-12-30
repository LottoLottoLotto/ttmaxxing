// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Clean-room JSON Schema Draft 2020-12 -> `GrammarProgram` compiler supporting:
// object/properties/required/additionalProperties, array/items/prefixItems/minItems/maxItems,
// string/minLength/maxLength/pattern/format, number/integer/minimum/maximum, boolean, null,
// enum, const, anyOf/oneOf/allOf, nullable type arrays, and recursive `$ref`/`$defs`/`definitions`.
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "json.h"
#include "nc_grammar_ir.h"

namespace q4gram {

class JsonSchemaCompiler {
  public:
    explicit JsonSchemaCompiler(GrammarProgram &prog, const Json &root_doc, bool permissive = false)
        : prog_(prog), root_(root_doc), permissive_(permissive) {
        init_primitives();
    }

    uint32_t compile(const Json &schema, uint32_t depth = 0u) {
        if (depth > 128u) {
            throw RequestError("JSON schema exceeds maximum nesting/reference depth (128)");
        }
        if (permissive_) {
            if (schema.type != Json::Type::object) {
                throw RequestError("JSON schema node must be an object");
            }
        } else {
            check_unsupported(schema);
        }
        auto check_no_val_siblings = [&](const char *primary, bool allow_type) {
            if (permissive_) {
                return;
            }
            static const char *kValKw[] = {"properties",
                                           "required",
                                           "additionalProperties",
                                           "items",
                                           "prefixItems",
                                           "minItems",
                                           "maxItems",
                                           "minLength",
                                           "maxLength",
                                           "pattern",
                                           "format",
                                           "minimum",
                                           "maximum",
                                           "exclusiveMinimum",
                                           "exclusiveMaximum",
                                           "anyOf",
                                           "oneOf",
                                           "allOf",
                                           "$ref",
                                           "const",
                                           "enum"};
            for (const char *k : kValKw) {
                if (std::string_view(k) == primary) {
                    continue;
                }
                if (schema.find(k) != nullptr) {
                    throw RequestError(std::string("unsupported sibling keyword '") + k + "' alongside '" + primary +
                                       "'");
                }
            }
            if (!allow_type && schema.find("type") != nullptr) {
                throw RequestError(std::string("unsupported sibling keyword 'type' alongside '") + primary + "'");
            }
        };
        if (const Json *ref = schema.find("$ref")) {
            if (ref->type != Json::Type::string) {
                throw RequestError("$ref must be a string");
            }
            check_no_val_siblings("$ref", false);
            return resolve_ref(ref->text, depth + 1u);
        }
        auto matches_declared_type = [](const Json &val, const Json *tp) -> bool {
            if (!tp || tp->type == Json::Type::null) {
                return true;
            }
            auto one_ok = [&](std::string_view t) -> bool {
                if (t == "null") {
                    return val.type == Json::Type::null;
                }
                if (t == "boolean") {
                    return val.type == Json::Type::boolean;
                }
                if (t == "integer") {
                    return val.type == Json::Type::number && std::isfinite(val.number) &&
                           std::floor(val.number) == val.number;
                }
                if (t == "number") {
                    return val.type == Json::Type::number && std::isfinite(val.number);
                }
                if (t == "string") {
                    return val.type == Json::Type::string;
                }
                if (t == "array") {
                    return val.type == Json::Type::array;
                }
                if (t == "object") {
                    return val.type == Json::Type::object;
                }
                return false;
            };
            if (tp->type == Json::Type::string) {
                return one_ok(tp->text);
            }
            if (tp->type == Json::Type::array) {
                for (const auto &it : tp->items) {
                    if (it.type == Json::Type::string && one_ok(it.text)) {
                        return true;
                    }
                }
                return false;
            }
            return true;
        };
        if (const Json *c = schema.find("const")) {
            check_no_val_siblings("const", true);
            if (!matches_declared_type(*c, schema.find("type"))) {
                throw RequestError("const value does not match declared sibling type");
            }
            return compile_const(*c, depth + 1u);
        }
        if (const Json *en = schema.find("enum")) {
            if (en->type != Json::Type::array || en->items.empty()) {
                throw RequestError("enum must be a non-empty array");
            }
            check_no_val_siblings("enum", true);
            const Json *tp = schema.find("type");
            const uint32_t r = prog_.new_rule();
            size_t n_valid = 0u;
            for (const auto &v : en->items) {
                if (!matches_declared_type(v, tp)) {
                    if (!permissive_) {
                        continue;
                    }
                }
                const uint32_t vr = compile_const(v, depth + 1u);
                prog_.add_alt(r, Alt{{prog_.make_ref(vr)}});
                ++n_valid;
            }
            if (n_valid == 0u) {
                throw RequestError("enum has no values matching declared sibling type");
            }
            return r;
        }
        const bool obj_with_comb = permissive_ && schema.find("properties") != nullptr;
        if (!obj_with_comb) {
            if (const Json *ao = schema.find("anyOf")) {
                check_no_val_siblings("anyOf", false);
                return compile_union(*ao, "anyOf", depth + 1u);
            }
            if (const Json *oo = schema.find("oneOf")) {
                check_no_val_siblings("oneOf", false);
                return compile_union(*oo, "oneOf", depth + 1u);
            }
            if (const Json *al = schema.find("allOf")) {
                check_no_val_siblings("allOf", false);
                return compile_all_of(*al, depth + 1u);
            }
        }

        if (const Json *tp = schema.find("type")) {
            if (tp->type == Json::Type::string) {
                return compile_typed(schema, tp->text, depth + 1u);
            }
            if (tp->type == Json::Type::array && !tp->items.empty()) {
                const uint32_t r = prog_.new_rule();
                for (const auto &it : tp->items) {
                    if (it.type != Json::Type::string) {
                        throw RequestError("type array entries must be strings");
                    }
                    const uint32_t br = compile_typed(schema, it.text, depth + 1u);
                    prog_.add_alt(r, Alt{{prog_.make_ref(br)}});
                }
                return r;
            }
            throw RequestError("schema 'type' must be a string or non-empty string array");
        }
        if (schema.find("properties") || schema.find("required") || schema.find("additionalProperties")) {
            return compile_object(schema, depth + 1u);
        }
        if (schema.find("items") || schema.find("prefixItems") || schema.find("minItems") || schema.find("maxItems")) {
            return compile_array(schema, depth + 1u);
        }
        if (schema.find("pattern") || schema.find("format") || schema.find("minLength") || schema.find("maxLength")) {
            return compile_string(schema);
        }
        if (schema.find("minimum") || schema.find("maximum") || schema.find("exclusiveMinimum") ||
            schema.find("exclusiveMaximum")) {
            return compile_number(schema, false);
        }
        return r_any_;
    }

    uint32_t ws_rule() const {
        return r_ws_;
    }
    uint32_t any_rule() const {
        return r_any_;
    }

    static void check_unsupported(const Json &s) {
        if (s.type != Json::Type::object) {
            throw RequestError("JSON schema node must be an object");
        }
        static const char *kBad[] = {"not",
                                     "if",
                                     "then",
                                     "else",
                                     "dependentRequired",
                                     "dependentSchemas",
                                     "dependencies",
                                     "patternProperties",
                                     "contains",
                                     "propertyNames",
                                     "unevaluatedProperties",
                                     "unevaluatedItems",
                                     "multipleOf",
                                     "minProperties",
                                     "maxProperties"};
        for (const char *k : kBad) {
            if (s.find(k) != nullptr) {
                throw RequestError(std::string("unsupported JSON Schema keyword '") + k + "'");
            }
        }
        if (const Json *ui = s.find("uniqueItems")) {
            if (ui->type != Json::Type::boolean) {
                throw RequestError("uniqueItems must be a boolean");
            }
            if (ui->boolean) {
                throw RequestError("unsupported JSON Schema keyword 'uniqueItems: true'");
            }
        }
    }

    static uint64_t parse_nonneg_int(const Json *j, const char *name) {
        if (!j) {
            return UINT64_MAX;
        }
        if (j->type != Json::Type::number || !std::isfinite(j->number) || j->number < 0.0 ||
            std::floor(j->number) != j->number) {
            throw RequestError(std::string("invalid ") + name);
        }
        if (j->number >= 18446744073709551615.0) {
            return UINT64_MAX;
        }
        return uint64_t(j->number);
    }

    static uint32_t bound_to_u32(uint64_t v) {
        return (v >= uint64_t(0xFFFFFFFFu)) ? 0xFFFFFFFFu : uint32_t(v);
    }

    static uint32_t parse_bound(const Json *j, const char *name, uint32_t max_allowed) {
        if (!j) {
            return 0xFFFFFFFFu;
        }
        const uint64_t v = parse_nonneg_int(j, name);
        if (v > uint64_t(max_allowed)) {
            throw RequestError(std::string("invalid ") + name);
        }
        return uint32_t(v);
    }

    static bool dfa_has_len_in_range(const ByteDfa &dfa, uint32_t min_l, uint32_t max_l) {
        const size_t n = dfa.trans.size();
        if (min_l > 4096u) {
            // Single O(V + E) iterative Tarjan SCC pass from dfa.start: a reachable non-empty cycle exists iff
            // any reachable state has a self-loop or belongs to an SCC of size >= 2!
            std::vector<uint32_t> disc(n, 0u);
            std::vector<uint32_t> low(n, 0u);
            std::vector<uint8_t> on_st(n, 0u);
            std::vector<size_t> tarjan_st;
            struct TarjanFrame {
                size_t u;
                uint32_t b;
            };
            std::vector<TarjanFrame> call_st;
            uint32_t timer = 0u;
            disc[dfa.start] = low[dfa.start] = ++timer;
            on_st[dfa.start] = 1u;
            tarjan_st.push_back(dfa.start);
            call_st.push_back(TarjanFrame{dfa.start, 0u});
            while (!call_st.empty()) {
                TarjanFrame &f = call_st.back();
                const size_t u = f.u;
                if (f.b < 256u) {
                    const uint16_t v = dfa.trans[u][f.b++];
                    if (v == ByteDfa::kDead) {
                        continue;
                    }
                    if (v == u) {
                        return true;
                    }
                    if (disc[v] == 0u) {
                        disc[v] = low[v] = ++timer;
                        on_st[v] = 1u;
                        tarjan_st.push_back(v);
                        call_st.push_back(TarjanFrame{v, 0u});
                    } else if (on_st[v]) {
                        low[u] = std::min(low[u], disc[v]);
                    }
                } else {
                    call_st.pop_back();
                    if (!call_st.empty()) {
                        const size_t p = call_st.back().u;
                        low[p] = std::min(low[p], low[u]);
                    }
                    if (low[u] == disc[u]) {
                        size_t scc_sz = 0u;
                        for (;;) {
                            const size_t w = tarjan_st.back();
                            tarjan_st.pop_back();
                            on_st[w] = 0u;
                            ++scc_sz;
                            if (w == u) {
                                break;
                            }
                        }
                        if (scc_sz >= 2u) {
                            return true;
                        }
                    }
                }
            }
            return false;
        }
        const uint32_t cap = std::min<uint32_t>(max_l, uint32_t(n) + min_l + 4u);
        std::vector<uint8_t> cur(n, 0u);
        std::vector<uint8_t> nxt(n, 0u);
        cur[dfa.start] = 1u;
        for (uint32_t len = 0u; len <= cap; ++len) {
            if (len >= min_l) {
                for (size_t s = 0u; s < n; ++s) {
                    if (cur[s] && dfa.is_accept(uint16_t(s))) {
                        return true;
                    }
                }
            }
            if (len == cap) {
                break;
            }
            std::fill(nxt.begin(), nxt.end(), 0u);
            bool any = false;
            for (size_t s = 0u; s < n; ++s) {
                if (!cur[s]) {
                    continue;
                }
                for (uint32_t b = 0u; b < 256u; ++b) {
                    const uint16_t t = dfa.trans[s][b];
                    if (t != ByteDfa::kDead) {
                        nxt[t] = 1u;
                        any = true;
                    }
                }
            }
            if (!any) {
                break;
            }
            cur.swap(nxt);
        }
        return false;
    }

  private:
    GrammarProgram &prog_;
    const Json &root_;
    bool permissive_ = false;
    std::unordered_map<std::string, uint32_t> ref_cache_;
    uint32_t r_ws_ = 0u, r_null_ = 0u, r_bool_ = 0u, r_int_ = 0u, r_num_ = 0u, r_str_ = 0u;
    uint32_t r_any_obj_ = 0u, r_any_arr_ = 0u, r_any_ = 0u;

    void init_primitives() {
        ByteSet ws;
        ws.set(' ');
        ws.set('\t');
        ws.set('\n');
        ws.set('\r');
        r_ws_ = prog_.new_rule();
        prog_.rules[r_ws_].alts.push_back(Alt{{prog_.make_cs(ws, 0u, 12u)}});

        r_null_ = prog_.new_rule();
        prog_.rules[r_null_].alts.push_back(Alt{{prog_.make_lit("null")}});

        r_bool_ = prog_.new_rule();
        prog_.rules[r_bool_].alts.push_back(Alt{{prog_.make_lit("true")}});
        prog_.rules[r_bool_].alts.push_back(Alt{{prog_.make_lit("false")}});

        r_int_ = prog_.new_rule();
        prog_.rules[r_int_].alts.push_back(Alt{{prog_.make_dfa(RegexCompiler::compile("^-?(0|[1-9][0-9]*)$"), false)}});

        r_num_ = prog_.new_rule();
        prog_.rules[r_num_].alts.push_back(
            Alt{{prog_.make_dfa(RegexCompiler::compile("^-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$"), false)}});

        r_str_ = prog_.new_rule();
        prog_.rules[r_str_].alts.push_back(
            Alt{{prog_.make_lit("\""), Elem{ElemKind::JsonString, 0u, 0u, 0u, 0xFFFFFFFFu}}});

        r_any_ = prog_.new_rule();
        r_any_obj_ = prog_.new_rule();
        r_any_arr_ = prog_.new_rule();

        const uint32_t pair = prog_.new_rule();
        prog_.rules[pair].alts.push_back(Alt{{prog_.make_ref(r_str_), prog_.make_ref(r_ws_), prog_.make_lit(":"),
                                              prog_.make_ref(r_ws_), prog_.make_ref(r_any_)}});
        const uint32_t ptail = prog_.new_rule();
        prog_.rules[ptail].alts.push_back(Alt{{}});
        prog_.rules[ptail].alts.push_back(Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_),
                                               prog_.make_ref(pair), prog_.make_ref(ptail)}});
        prog_.rules[r_any_obj_].alts.push_back(Alt{{prog_.make_lit("{"), prog_.make_ref(r_ws_), prog_.make_lit("}")}});
        prog_.rules[r_any_obj_].alts.push_back(
            Alt{{prog_.make_lit("{"), prog_.make_ref(r_ws_), prog_.make_ref(pair), prog_.make_ref(ptail),
                 prog_.make_ref(r_ws_), prog_.make_lit("}")}});

        const uint32_t atail = prog_.new_rule();
        prog_.rules[atail].alts.push_back(Alt{{}});
        prog_.rules[atail].alts.push_back(Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_),
                                               prog_.make_ref(r_any_), prog_.make_ref(atail)}});
        prog_.rules[r_any_arr_].alts.push_back(Alt{{prog_.make_lit("["), prog_.make_ref(r_ws_), prog_.make_lit("]")}});
        prog_.rules[r_any_arr_].alts.push_back(
            Alt{{prog_.make_lit("["), prog_.make_ref(r_ws_), prog_.make_ref(r_any_), prog_.make_ref(atail),
                 prog_.make_ref(r_ws_), prog_.make_lit("]")}});

        for (uint32_t sub : {r_null_, r_bool_, r_num_, r_str_, r_any_obj_, r_any_arr_}) {
            prog_.rules[r_any_].alts.push_back(Alt{{prog_.make_ref(sub)}});
        }
    }

    const Json &lookup_pointer(std::string_view ref) const {
        if (ref.empty() || ref[0] != '#') {
            throw RequestError("external $ref '" + std::string(ref) + "' is not supported (local '#/$defs/...' only)");
        }
        const Json *cur = &root_;
        size_t i = 1u;
        while (i < ref.size()) {
            if (ref[i] != '/') {
                throw RequestError("invalid $ref JSON pointer: " + std::string(ref));
            }
            ++i;
            const size_t next = ref.find('/', i);
            std::string seg(ref.substr(i, next == std::string_view::npos ? ref.size() - i : next - i));
            std::string dec;
            for (size_t k = 0u; k < seg.size(); ++k) {
                if (seg[k] == '~') {
                    if (k + 1u >= seg.size() || (seg[k + 1u] != '0' && seg[k + 1u] != '1')) {
                        throw RequestError("invalid '~' escape in $ref JSON pointer: " + std::string(ref));
                    }
                    dec.push_back(seg[k + 1u] == '1' ? '/' : '~');
                    ++k;
                } else {
                    dec.push_back(seg[k]);
                }
            }
            if (cur->type == Json::Type::object) {
                cur = cur->find(dec);
                if (!cur) {
                    throw RequestError("unresolved $ref: " + std::string(ref));
                }
            } else if (cur->type == Json::Type::array) {
                if (dec.empty() || (dec.size() > 1u && dec[0] == '0')) {
                    throw RequestError("invalid array index in $ref: " + std::string(ref));
                }
                size_t idx = 0u;
                for (char ch : dec) {
                    if (ch < '0' || ch > '9') {
                        throw RequestError("invalid array index in $ref: " + std::string(ref));
                    }
                    idx = idx * 10u + size_t(ch - '0');
                    if (idx >= cur->items.size()) {
                        throw RequestError("out-of-range array $ref: " + std::string(ref));
                    }
                }
                cur = &cur->items[idx];
            } else {
                throw RequestError("unresolved $ref: " + std::string(ref));
            }
            if (next == std::string_view::npos) {
                break;
            }
            i = next;
        }
        return *cur;
    }

    uint32_t resolve_ref(const std::string &ref, uint32_t depth) {
        if (depth > 128u) {
            throw RequestError("$ref chain exceeds maximum depth (128)");
        }
        if (auto it = ref_cache_.find(ref); it != ref_cache_.end()) {
            return it->second;
        }
        const Json *target_ptr = nullptr;
        try {
            target_ptr = &lookup_pointer(ref);
        } catch (const RequestError &) {
            if (permissive_) {
                return r_any_;
            }
            throw;
        }
        const uint32_t placeholder = prog_.new_rule();
        ref_cache_[ref] = placeholder;
        const uint32_t compiled = compile(*target_ptr, depth + 1u);
        prog_.add_alt(placeholder, Alt{{prog_.make_ref(compiled)}});
        return placeholder;
    }

    uint32_t compile_union(const Json &arr, const char *kw, uint32_t depth) {
        if (arr.type != Json::Type::array || arr.items.empty()) {
            throw RequestError(std::string(kw) + " must be a non-empty array");
        }
        const uint32_t r = prog_.new_rule();
        for (const auto &sub : arr.items) {
            const uint32_t sr = compile(sub, depth + 1u);
            prog_.add_alt(r, Alt{{prog_.make_ref(sr)}});
        }
        return r;
    }

    uint32_t compile_all_of(const Json &arr, uint32_t depth) {
        if (arr.type != Json::Type::array || arr.items.empty()) {
            throw RequestError("allOf must be a non-empty array");
        }
        if (arr.items.size() == 1u) {
            return compile(arr.items[0], depth + 1u);
        }
        Json merged;
        merged.type = Json::Type::object;
        Json props;
        props.type = Json::Type::object;
        Json req;
        req.type = Json::Type::array;
        std::unordered_set<std::string> seen_props;
        bool has_add_false = false;
        for (const auto &item : arr.items) {
            const Json *s = &item;
            std::unordered_set<std::string> ref_vis;
            while (const Json *ref = s->find("$ref")) {
                if (ref->type != Json::Type::string) {
                    throw RequestError("$ref in allOf must be a string");
                }
                if (!ref_vis.insert(ref->text).second) {
                    throw RequestError("cyclic $ref inside allOf");
                }
                try {
                    s = &lookup_pointer(ref->text);
                } catch (const RequestError &) {
                    if (permissive_) {
                        return r_any_;
                    }
                    throw;
                }
            }
            if (!permissive_) {
                check_unsupported(*s);
            } else if (s->type != Json::Type::object) {
                return r_any_;
            }
            if (s->find("anyOf") || s->find("oneOf") || s->find("allOf") || s->find("enum") || s->find("const") ||
                s->find("minimum") || s->find("maximum") || s->find("minLength") || s->find("pattern") ||
                s->find("items")) {
                if (permissive_) {
                    return r_any_;
                }
                throw RequestError("multi-branch allOf only supports merging object schemas");
            }
            if (const Json *tp = s->find("type"); tp && (tp->type != Json::Type::string || tp->text != "object")) {
                if (permissive_) {
                    return r_any_;
                }
                throw RequestError("multi-branch allOf only supports object schemas");
            }
            if (const Json *p = s->find("properties")) {
                if (p->type != Json::Type::object) {
                    throw RequestError("properties inside allOf must be an object");
                }
                for (const auto &kv : p->fields) {
                    if (!seen_props.insert(kv.first).second) {
                        if (permissive_) {
                            continue;
                        }
                        throw RequestError("duplicate property '" + kv.first +
                                           "' across allOf branches is unsupported");
                    }
                    props.fields.push_back(kv);
                }
            }
            if (const Json *rq = s->find("required")) {
                if (rq->type != Json::Type::array) {
                    throw RequestError("required inside allOf must be an array");
                }
                for (const auto &it : rq->items) {
                    if (it.type != Json::Type::string) {
                        throw RequestError("required entries must be strings");
                    }
                    req.items.push_back(it);
                }
            }
            if (const Json *ap = s->find("additionalProperties")) {
                if (ap->type == Json::Type::boolean) {
                    if (!ap->boolean) {
                        has_add_false = true;
                    }
                } else if (!permissive_) {
                    throw RequestError("schema-valued additionalProperties inside multi-branch allOf is unsupported");
                }
            }
        }
        merged.fields.push_back({"type", Json{Json::Type::string, false, 0.0, "object", {}, {}}});
        merged.fields.push_back({"properties", std::move(props)});
        if (!req.items.empty()) {
            merged.fields.push_back({"required", std::move(req)});
        }
        if (has_add_false) {
            merged.fields.push_back({"additionalProperties", Json{Json::Type::boolean, false, 0.0, "", {}, {}}});
        }
        return compile_object(merged, depth + 1u);
    }

    uint32_t compile_const(const Json &v, uint32_t depth) {
        if (depth > 128u) {
            throw RequestError("const schema exceeds maximum nesting depth");
        }
        if (v.type == Json::Type::null) {
            return r_null_;
        }
        const uint32_t r = prog_.new_rule();
        if (v.type == Json::Type::boolean) {
            prog_.add_alt(r, Alt{{prog_.make_lit(v.boolean ? "true" : "false")}});
            return r;
        }
        if (v.type == Json::Type::number) {
            std::string s = v.text.empty() ? python_float(v.number) : v.text;
            prog_.add_alt(r, Alt{{prog_.make_lit(s)}});
            return r;
        }
        if (v.type == Json::Type::string) {
            std::string s;
            append_json(s, v.text);
            prog_.add_alt(r, Alt{{prog_.make_lit(s)}});
            return r;
        }
        if (v.type == Json::Type::array) {
            if (v.items.size() > 2048u) {
                throw RequestError("const array exceeds 2048 items");
            }
            Alt a;
            a.elems.push_back(prog_.make_lit("["));
            a.elems.push_back(prog_.make_ref(r_ws_));
            for (size_t i = 0u; i < v.items.size(); ++i) {
                if (i) {
                    a.elems.push_back(prog_.make_ref(r_ws_));
                    a.elems.push_back(prog_.make_lit(","));
                    a.elems.push_back(prog_.make_ref(r_ws_));
                }
                a.elems.push_back(prog_.make_ref(compile_const(v.items[i], depth + 1u)));
            }
            a.elems.push_back(prog_.make_ref(r_ws_));
            a.elems.push_back(prog_.make_lit("]"));
            prog_.add_alt(r, std::move(a));
            return r;
        }
        if (v.fields.size() > 2048u) {
            throw RequestError("const object exceeds 2048 keys");
        }
        Alt a;
        a.elems.push_back(prog_.make_lit("{"));
        a.elems.push_back(prog_.make_ref(r_ws_));
        for (size_t i = 0u; i < v.fields.size(); ++i) {
            if (i) {
                a.elems.push_back(prog_.make_ref(r_ws_));
                a.elems.push_back(prog_.make_lit(","));
                a.elems.push_back(prog_.make_ref(r_ws_));
            }
            std::string k;
            append_json(k, v.fields[i].first);
            a.elems.push_back(prog_.make_lit(k));
            a.elems.push_back(prog_.make_ref(r_ws_));
            a.elems.push_back(prog_.make_lit(":"));
            a.elems.push_back(prog_.make_ref(r_ws_));
            a.elems.push_back(prog_.make_ref(compile_const(v.fields[i].second, depth + 1u)));
        }
        a.elems.push_back(prog_.make_ref(r_ws_));
        a.elems.push_back(prog_.make_lit("}"));
        prog_.add_alt(r, std::move(a));
        return r;
    }

    uint32_t compile_typed(const Json &s, std::string_view t, uint32_t depth) {
        if (t == "null") {
            return r_null_;
        }
        if (t == "boolean") {
            return r_bool_;
        }
        if (t == "integer") {
            return compile_number(s, true);
        }
        if (t == "number") {
            return compile_number(s, false);
        }
        if (t == "string") {
            return compile_string(s);
        }
        if (t == "array") {
            return compile_array(s, depth + 1u);
        }
        if (t == "object") {
            return compile_object(s, depth + 1u);
        }
        throw RequestError("unknown JSON Schema type '" + std::string(t) + "'");
    }

    uint32_t compile_number(const Json &s, bool is_int) {
        const Json *mn = s.find("minimum");
        const Json *mx = s.find("maximum");
        const Json *emn = s.find("exclusiveMinimum");
        const Json *emx = s.find("exclusiveMaximum");
        if (!mn && !mx && !emn && !emx) {
            return is_int ? r_int_ : r_num_;
        }
        auto req_num = [](const Json *j, const char *kw) -> double {
            if (j->type != Json::Type::number || !std::isfinite(j->number)) {
                throw RequestError(std::string(kw) + " must be a finite number");
            }
            return j->number;
        };
        double lo = -1e18;
        double hi = 1e18;
        std::string lo_lex;
        std::string hi_lex;
        bool has_lo = false;
        bool has_hi = false;
        bool lo_excl = false;
        bool hi_excl = false;
        if (mn) {
            lo = req_num(mn, "minimum");
            lo_lex = mn->text;
            has_lo = true;
        }
        if (emn) {
            if (emn->type == Json::Type::boolean) {
                if (emn->boolean && has_lo) {
                    lo_excl = true;
                }
            } else {
                const double v = req_num(emn, "exclusiveMinimum");
                bool tighter = !has_lo;
                if (has_lo) {
                    dec_detail::DecBound da{}, db{};
                    if (!lo_lex.empty() && !emn->text.empty() && dec_detail::parse_dec_bound_str(lo_lex, da) &&
                        dec_detail::parse_dec_bound_str(emn->text, db)) {
                        const int c = dec_detail::dec_cmp(db, da);
                        tighter = (c > 0) || (c == 0);
                    } else {
                        tighter = (v >= lo);
                    }
                }
                if (tighter) {
                    lo = v;
                    lo_lex = emn->text;
                    lo_excl = true;
                }
                has_lo = true;
            }
        }
        if (mx) {
            hi = req_num(mx, "maximum");
            hi_lex = mx->text;
            has_hi = true;
        }
        if (emx) {
            if (emx->type == Json::Type::boolean) {
                if (emx->boolean && has_hi) {
                    hi_excl = true;
                }
            } else {
                const double v = req_num(emx, "exclusiveMaximum");
                bool tighter = !has_hi;
                if (has_hi) {
                    dec_detail::DecBound da{}, db{};
                    if (!hi_lex.empty() && !emx->text.empty() && dec_detail::parse_dec_bound_str(hi_lex, da) &&
                        dec_detail::parse_dec_bound_str(emx->text, db)) {
                        const int c = dec_detail::dec_cmp(db, da);
                        tighter = (c < 0) || (c == 0);
                    } else {
                        tighter = (v <= hi);
                    }
                }
                if (tighter) {
                    hi = v;
                    hi_lex = emx->text;
                    hi_excl = true;
                }
                has_hi = true;
            }
        }
        if (is_int) {
            int64_t ilo = 0;
            int64_t ihi = 0;
            const bool ok_lo = !has_lo || parse_exact_int_bound(lo_lex, lo, true, lo_excl, ilo);
            const bool ok_hi = !has_hi || parse_exact_int_bound(hi_lex, hi, false, hi_excl, ihi);
            if (!ok_lo || !ok_hi) {
                if (!permissive_) {
                    throw RequestError("strict integer schema bound exceeds exact representable range/precision");
                }
                if (has_lo && lo >= 0.0) {
                    const uint32_t r = prog_.new_rule();
                    prog_.add_alt(r, Alt{{prog_.make_dfa(RegexCompiler::compile("^(0|[1-9][0-9]*)$"), false)}});
                    return r;
                }
                return r_int_;
            }
            std::string rx;
            if (has_lo && has_hi) {
                if (ilo > ihi) {
                    throw RequestError("integer schema has no valid integer in range");
                }
                rx = build_int_range_regex(ilo, ihi);
            } else if (has_lo) {
                rx = build_int_ge_regex(ilo);
            } else {
                rx = build_int_le_regex(ihi);
            }
            const uint32_t r = prog_.new_rule();
            prog_.add_alt(r, Alt{{prog_.make_dfa(RegexCompiler::compile(rx), false)}});
            return r;
        }
        std::string num_rx;
        if (build_decimal_number_range_regex_lex(has_lo, lo, lo_lex, lo_excl, has_hi, hi, hi_lex, hi_excl, num_rx)) {
            try {
                ByteDfa dfa = RegexCompiler::compile(num_rx);
                const uint32_t r = prog_.new_rule();
                prog_.add_alt(r, Alt{{prog_.make_dfa(std::move(dfa), false)}});
                return r;
            } catch (const RequestError &) {
                if (!permissive_) {
                    throw RequestError("strict number schema bounds exceed DFA state limit");
                }
            }
        } else if (!permissive_) {
            throw RequestError("strict number schema bounds exceed supported decimal precision/range");
        }
        if (has_lo && has_hi && (lo > hi || (lo == hi && (lo_excl || hi_excl)))) {
            throw RequestError("numeric schema has empty valid interval");
        }
        if (has_lo && lo >= 0.0) {
            const uint32_t r = prog_.new_rule();
            const char *rx = (lo == 0.0 && lo_excl)
                                 ? "^(([1-9][0-9]*(\\.[0-9]+)?)|(0\\.[0-9]*[1-9][0-9]*))([eE][+-]?[0-9]+)?$"
                                 : "^(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$";
            prog_.add_alt(r, Alt{{prog_.make_dfa(RegexCompiler::compile(rx), false)}});
            return r;
        }
        return r_num_;
    }

    uint32_t compile_string(const Json &s) {
        const uint64_t min_v = s.find("minLength") ? parse_nonneg_int(s.find("minLength"), "minLength") : 0ull;
        const uint64_t max_v = s.find("maxLength") ? parse_nonneg_int(s.find("maxLength"), "maxLength") : UINT64_MAX;
        if (min_v > max_v) {
            throw RequestError("string schema minLength > maxLength");
        }
        const uint32_t min_l = (min_v >= uint64_t(0xFFFFFFFFu)) ? 0xFFFFFFFEu : uint32_t(min_v);
        const uint32_t max_l = bound_to_u32(max_v);
        std::string pat;
        if (const Json *p = s.find("pattern")) {
            if (p->type != Json::Type::string) {
                throw RequestError("pattern must be a string");
            }
            pat = p->text;
        } else if (const Json *f = s.find("format")) {
            if (f->type != Json::Type::string) {
                throw RequestError("format must be a string");
            }
            pat = std::string(RegexCompiler::format_to_pattern(f->text));
        }
        if (pat.empty() && min_l == 0u && max_l == 0xFFFFFFFFu) {
            return r_str_;
        }
        const uint32_t r = prog_.new_rule();
        if (!pat.empty()) {
            try {
                ByteDfa dfa = RegexCompiler::compile(pat);
                if (!dfa_has_len_in_range(dfa, min_l, max_l)) {
                    throw RequestError("string schema pattern/format is unsatisfiable for given minLength/maxLength");
                }
                prog_.add_alt(r, Alt{{prog_.make_lit("\""), prog_.make_dfa(std::move(dfa), true, min_l, max_l)}});
                return r;
            } catch (const RequestError &) {
                if (!permissive_) {
                    throw;
                }
            }
        }
        prog_.add_alt(r, Alt{{prog_.make_lit("\""), Elem{ElemKind::JsonString, 0u, 0u, min_l, max_l}}});
        return r;
    }

    uint32_t compile_array(const Json &s, uint32_t depth) {
        const uint64_t min_v = s.find("minItems") ? parse_nonneg_int(s.find("minItems"), "minItems") : 0ull;
        const uint64_t max_v = s.find("maxItems") ? parse_nonneg_int(s.find("maxItems"), "maxItems") : UINT64_MAX;
        if (min_v > max_v) {
            throw RequestError("array schema minItems > maxItems");
        }
        const uint32_t min_i = (min_v >= uint64_t(0xFFFFFFFFu)) ? 0xFFFFFFFEu : uint32_t(min_v);
        const uint32_t max_i = bound_to_u32(max_v);

        std::vector<uint32_t> pfx;
        const Json *pi = s.find("prefixItems");
        const Json *it = s.find("items");
        const bool draft7_tuple = (!pi && it && it->type == Json::Type::array);
        const Json *tuple_src = pi ? pi : (draft7_tuple ? it : nullptr);
        if (tuple_src) {
            if (tuple_src->type != Json::Type::array) {
                throw RequestError("prefixItems must be an array");
            }
            if (tuple_src->items.size() > 1024u) {
                throw RequestError("prefixItems exceeds limit 1024");
            }
            for (const auto &el : tuple_src->items) {
                pfx.push_back(compile(el, depth + 1u));
            }
        }
        bool allow_tail = true;
        uint32_t item_r = r_any_;
        const Json *tail_schema = draft7_tuple ? s.find("additionalItems") : it;
        if (tail_schema) {
            if (tail_schema->type == Json::Type::boolean) {
                allow_tail = tail_schema->boolean;
            } else if (tail_schema->type == Json::Type::object) {
                item_r = compile(*tail_schema, depth + 1u);
            } else if (!permissive_) {
                throw RequestError("items schema must be a boolean or object");
            }
        }
        if (!allow_tail && uint64_t(min_i) > uint64_t(pfx.size())) {
            throw RequestError("array minItems exceeds tuple length");
        }

        const uint32_t r = prog_.new_rule();
        const uint32_t p_eff = uint32_t(std::min<uint64_t>(uint64_t(pfx.size()), uint64_t(max_i)));
        const uint32_t comma_item = prog_.new_rule();
        prog_.add_alt(comma_item,
                      Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_), prog_.make_ref(item_r)}});

        if (p_eff == 0u) {
            if (min_i == 0u) {
                prog_.add_alt(r, Alt{{prog_.make_lit("["), prog_.make_ref(r_ws_), prog_.make_lit("]")}});
            }
            if (allow_tail && max_i >= 1u) {
                const uint32_t rem_min = (min_i > 0u) ? (min_i - 1u) : 0u;
                const uint32_t rem_max = (max_i == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (max_i - 1u);
                Alt a;
                a.elems.push_back(prog_.make_lit("["));
                a.elems.push_back(prog_.make_ref(r_ws_));
                a.elems.push_back(prog_.make_ref(item_r));
                if (rem_max > 0u) {
                    a.elems.push_back(prog_.make_repeat(comma_item, rem_min, rem_max));
                }
                a.elems.push_back(prog_.make_ref(r_ws_));
                a.elems.push_back(prog_.make_lit("]"));
                prog_.add_alt(r, std::move(a));
            }
            return r;
        }

        const uint32_t tail_r = prog_.new_rule();
        if (allow_tail && max_i > p_eff) {
            const uint32_t rem_min = (min_i > p_eff) ? (min_i - p_eff) : 0u;
            const uint32_t rem_max = (max_i == 0xFFFFFFFFu) ? 0xFFFFFFFFu : (max_i - p_eff);
            prog_.add_alt(tail_r, Alt{{prog_.make_repeat(comma_item, rem_min, rem_max), prog_.make_ref(r_ws_),
                                       prog_.make_lit("]")}});
        } else {
            prog_.add_alt(tail_r, Alt{{prog_.make_ref(r_ws_), prog_.make_lit("]")}});
        }
        uint32_t next_r = tail_r;
        for (int i = int(p_eff) - 1; i >= 0; --i) {
            const uint32_t cur = prog_.new_rule();
            if (uint32_t(i) >= min_i) {
                prog_.add_alt(cur, Alt{{prog_.make_ref(r_ws_), prog_.make_lit("]")}});
            }
            Alt a;
            if (i > 0) {
                a.elems.push_back(prog_.make_ref(r_ws_));
                a.elems.push_back(prog_.make_lit(","));
                a.elems.push_back(prog_.make_ref(r_ws_));
            }
            a.elems.push_back(prog_.make_ref(pfx[size_t(i)]));
            a.elems.push_back(prog_.make_ref(next_r));
            prog_.add_alt(cur, std::move(a));
            next_r = cur;
        }
        prog_.add_alt(r, Alt{{prog_.make_lit("["), prog_.make_ref(r_ws_), prog_.make_ref(next_r)}});
        return r;
    }

    uint32_t compile_object(const Json &s, uint32_t depth) {
        const Json *props = s.find("properties");
        const Json *req_j = s.find("required");
        const Json *ap = s.find("additionalProperties");
        bool allow_extra = true;
        uint32_t extra_val_r = r_any_;
        if (ap) {
            if (ap->type == Json::Type::boolean) {
                allow_extra = ap->boolean;
            } else if (ap->type == Json::Type::object) {
                extra_val_r = compile(*ap, depth + 1u);
            } else {
                throw RequestError("additionalProperties must be a boolean or schema object");
            }
        }
        std::unordered_set<std::string> req_set;
        std::vector<std::string> req_order;
        if (req_j) {
            if (req_j->type != Json::Type::array) {
                throw RequestError("required must be an array");
            }
            for (const auto &it : req_j->items) {
                if (it.type != Json::Type::string) {
                    throw RequestError("required entries must be strings");
                }
                if (req_set.insert(it.text).second) {
                    req_order.push_back(it.text);
                }
            }
        }
        struct PropItem {
            std::string name;
            uint32_t val_r;
            bool req;
        };
        std::vector<PropItem> plist;
        std::unordered_map<std::string, size_t> seen_p;
        if (props) {
            if (props->type != Json::Type::object) {
                throw RequestError("properties must be an object");
            }
            if (props->fields.size() > 2048u) {
                throw RequestError("object schema exceeds 2048 properties");
            }
            for (const auto &kv : props->fields) {
                const uint32_t vr = compile(kv.second, depth + 1u);
                if (auto it = seen_p.find(kv.first); it != seen_p.end()) {
                    plist[it->second].val_r = vr;
                } else {
                    seen_p[kv.first] = plist.size();
                    plist.push_back({kv.first, vr, req_set.count(kv.first) > 0u});
                }
            }
        }
        for (const auto &rk : req_order) {
            if (!seen_p.count(rk)) {
                if (!allow_extra && !permissive_) {
                    throw RequestError("required property '" + rk + "' missing from properties");
                }
                plist.push_back({rk, allow_extra ? extra_val_r : r_any_, true});
            }
        }
        if (plist.empty() && allow_extra && extra_val_r == r_any_) {
            return r_any_obj_;
        }

        const uint32_t end_no = prog_.new_rule();
        const uint32_t end_yes = prog_.new_rule();
        prog_.add_alt(end_no, Alt{{prog_.make_ref(r_ws_), prog_.make_lit("}")}});
        prog_.add_alt(end_yes, Alt{{prog_.make_ref(r_ws_), prog_.make_lit("}")}});
        if (allow_extra) {
            const uint32_t ep = prog_.new_rule();
            prog_.add_alt(ep, Alt{{prog_.make_ref(r_str_), prog_.make_ref(r_ws_), prog_.make_lit(":"),
                                   prog_.make_ref(r_ws_), prog_.make_ref(extra_val_r)}});
            prog_.add_alt(end_no, Alt{{prog_.make_ref(ep), prog_.make_ref(end_yes)}});
            prog_.add_alt(end_yes, Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_),
                                        prog_.make_ref(ep), prog_.make_ref(end_yes)}});
        }
        uint32_t next_no = end_no;
        uint32_t next_yes = end_yes;
        for (int i = int(plist.size()) - 1; i >= 0; --i) {
            const auto &pi = plist[size_t(i)];
            std::string klit;
            append_json(klit, pi.name);
            const uint32_t cur_no = prog_.new_rule();
            const uint32_t cur_yes = prog_.new_rule();
            prog_.add_alt(cur_no, Alt{{prog_.make_lit(klit), prog_.make_ref(r_ws_), prog_.make_lit(":"),
                                       prog_.make_ref(r_ws_), prog_.make_ref(pi.val_r), prog_.make_ref(next_yes)}});
            prog_.add_alt(cur_yes, Alt{{prog_.make_ref(r_ws_), prog_.make_lit(","), prog_.make_ref(r_ws_),
                                        prog_.make_lit(klit), prog_.make_ref(r_ws_), prog_.make_lit(":"),
                                        prog_.make_ref(r_ws_), prog_.make_ref(pi.val_r), prog_.make_ref(next_yes)}});
            if (!pi.req) {
                prog_.add_alt(cur_no, Alt{{prog_.make_ref(next_no)}});
                prog_.add_alt(cur_yes, Alt{{prog_.make_ref(next_yes)}});
            }
            next_no = cur_no;
            next_yes = cur_yes;
        }
        const uint32_t r = prog_.new_rule();
        prog_.add_alt(r, Alt{{prog_.make_lit("{"), prog_.make_ref(r_ws_), prog_.make_ref(next_no)}});
        return r;
    }
};

inline std::shared_ptr<GrammarProgram> compile_json_schema(const Json &schema, bool allow_think,
                                                           uint32_t think_budget = 0u) {
    auto prog = std::make_shared<GrammarProgram>();
    prog->allow_think = allow_think;
    prog->think_budget = think_budget;
    JsonSchemaCompiler comp(*prog, schema);
    const uint32_t body = comp.compile(schema);
    const uint32_t root = prog->new_rule();
    ByteSet nl_end;
    nl_end.set('\n');
    nl_end.set(' ');
    prog->rules[root].alts.push_back(Alt{{prog->make_ref(body), prog->make_cs(nl_end, 0u, 2u)}});
    prog->root_rule = root;
    prog->validate_productive();
    std::vector<Thread> init_threads;
    bool truncated = false;
    GrammarState::expand_root(*prog, init_threads, &truncated);
    if (init_threads.empty()) {
        throw RequestError("JSON schema grammar is unsatisfiable (empty initial state)");
    }
    if (truncated) {
        throw RequestError("JSON schema exceeds grammar expansion budget");
    }
    return prog;
}

} // namespace q4gram
